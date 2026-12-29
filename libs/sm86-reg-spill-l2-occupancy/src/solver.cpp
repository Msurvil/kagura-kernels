// SPDX-License-Identifier: MIT
#include <smocc/solver.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace smocc {

std::string_view name(Arch arch) noexcept {
    switch (arch) {
    case Arch::sm_86: return "sm_86";
    case Arch::sm_89: return "sm_89";
    case Arch::sm_120: return "sm_120";
    }
    return "unknown";
}

std::optional<Arch> parse_arch(std::string_view text) noexcept {
    for (auto arch : {Arch::sm_86, Arch::sm_89, Arch::sm_120}) {
        if (text == name(arch)) return arch;
    }
    return std::nullopt;
}

std::string_view name(Status status) noexcept {
    switch (status) {
    case Status::ok: return "ok";
    case Status::invalid_device: return "invalid_device";
    case Status::invalid_threads: return "invalid_threads";
    case Status::invalid_registers: return "invalid_registers";
    case Status::invalid_smem: return "invalid_smem";
    case Status::invalid_barriers: return "invalid_barriers";
    case Status::register_block_limit: return "register_block_limit";
    case Status::traffic_overflow: return "traffic_overflow";
    }
    return "unknown";
}

std::string_view name(Bound bound) noexcept {
    switch (bound) {
    case Bound::unavailable: return "unavailable";
    case Bound::idle: return "idle";
    case Bound::memory: return "memory";
    case Bound::tensor: return "tensor";
    case Bound::balanced: return "balanced";
    }
    return "unknown";
}

namespace {
constexpr unsigned ceil_div(unsigned n, unsigned d) noexcept {
    return n / d + (n % d != 0);
}
constexpr unsigned round_up(unsigned n, unsigned quantum) noexcept {
    return ceil_div(n, quantum) * quantum;
}

Status validate(const Kernel& k, Device d) noexcept {
    if (!Limits::blocks_per_sm(d.arch) || !d.tensor_flops_per_s ||
        !d.bandwidth_bytes_per_s || !d.l2_bytes) return Status::invalid_device;
    if (!k.block_threads || k.block_threads > Limits::max_threads_per_block)
        return Status::invalid_threads;
    if (k.registers_per_thread > Limits::max_registers_per_thread)
        return Status::invalid_registers;
    if (k.smem_bytes > Limits::smem_per_sm - Limits::reserved_smem)
        return Status::invalid_smem;
    if (k.barriers > 16) return Status::invalid_barriers;
    if (k.read_bytes > (std::numeric_limits<std::uint64_t>::max)() - k.write_bytes)
        return Status::traffic_overflow;
    return Status::ok;
}

void residency(const Kernel& k, Arch arch, Analysis& a) noexcept {
    using L = Limits;
    const unsigned slots = L::blocks_per_sm(arch);
    const unsigned warps = ceil_div(k.block_threads, L::warp_size);
    a.warps_per_block = warps;
    a.block_limit_warps = std::min(slots, L::warps_per_sm / warps);

    // Each scheduler has its own register pool. Unused tails cannot be pooled.
    a.registers_per_warp = round_up(k.registers_per_thread * L::warp_size, L::register_quantum);
    a.registers_per_block = warps * a.registers_per_warp;
    a.block_limit_registers = slots;
    if (a.registers_per_warp) {
        constexpr unsigned pool = L::registers_per_sm / L::partitions;
        const unsigned warp_capacity = (pool / a.registers_per_warp) * L::partitions;
        a.block_limit_registers = std::min(slots, warp_capacity / warps);
        // The single-block admission check rounds up to a full partition group.
        if (round_up(warps, L::partitions) * a.registers_per_warp > L::registers_per_sm)
            a.block_limit_registers = 0;
    }

    a.smem_allocated_per_block = round_up(static_cast<unsigned>(k.smem_bytes)
                                         + L::reserved_smem, L::smem_quantum);
    a.block_limit_smem = std::min(slots, L::smem_per_sm / a.smem_allocated_per_block);
    a.block_limit_barriers = arch == Arch::sm_120 && k.barriers ? slots / k.barriers : slots;
    a.active_blocks_per_sm = std::min({a.block_limit_warps, a.block_limit_registers,
                                       a.block_limit_smem, a.block_limit_barriers});
    a.active_warps_per_sm = a.active_blocks_per_sm * warps;
    a.occupancy_pct = 100.0 * a.active_warps_per_sm / L::warps_per_sm;
    if (!a.active_blocks_per_sm) a.status = Status::register_block_limit;
}

// Exact high and low halves for comparing FLOPs * bandwidth with bytes * peak.
// Converting to double first can turn distinct workloads into a false tie.
constexpr auto product(std::uint64_t x, std::uint64_t y) noexcept {
    constexpr std::uint64_t mask = 0xffffffff;
    const auto lo = (x & mask) * (y & mask);
    const auto mid1 = (x >> 32) * (y & mask);
    const auto mid2 = (x & mask) * (y >> 32);
    const auto carry = (lo >> 32) + (mid1 & mask) + (mid2 & mask);
    const auto hi = (x >> 32) * (y >> 32) + (mid1 >> 32) + (mid2 >> 32) + (carry >> 32);
    return std::pair{hi, (carry << 32) | (lo & mask)};
}

void roofline(const Kernel& k, Device d, Analysis& a) noexcept {
    a.traffic_bytes = k.read_bytes + k.write_bytes;
    a.working_set_bytes = k.working_set_bytes.value_or(a.traffic_bytes);
    a.l2_fit = a.working_set_bytes <= d.l2_bytes;
    a.l2_pressure = static_cast<double>(a.working_set_bytes) / static_cast<double>(d.l2_bytes);
    if (!a.l2_fit) a.l2_excess_bytes = a.working_set_bytes - d.l2_bytes;
    const double traffic = static_cast<double>(a.traffic_bytes);
    const double flops = static_cast<double>(k.flops);
    if (a.traffic_bytes) a.flops_per_byte = flops / traffic;
    if (a.status != Status::ok) return;
    if (!k.flops && !a.traffic_bytes) {
        a.bound = Bound::idle;
        return;
    }

    const double peak = static_cast<double>(d.tensor_flops_per_s);
    const double compute_time = flops / peak;
    const double memory_time = traffic / static_cast<double>(d.bandwidth_bytes_per_s);
    a.min_seconds = std::max(compute_time, memory_time);
    const auto work = product(k.flops, d.bandwidth_bytes_per_s);
    const auto ridge = product(a.traffic_bytes, d.tensor_flops_per_s);
    if (work >= ridge) {
        a.bound = work == ridge ? Bound::balanced : Bound::tensor;
        a.attainable_flops_per_s = peak;
        a.sol_pct = 100.0;
    } else {
        a.bound = Bound::memory;
        a.attainable_flops_per_s = std::min(peak, flops / memory_time);
        a.sol_pct = 100.0 * std::min(1.0, compute_time / memory_time);
    }
}
} // namespace

Banking shared_read(unsigned lanes, std::uint32_t stride_words) noexcept {
    lanes = std::min(lanes, Limits::warp_size);
    if (!lanes) return {};
    if (!stride_words) return {1, 1, lanes > 1};
    const unsigned period = Limits::banks / std::gcd(stride_words, Limits::banks);
    return {std::min(lanes, period), ceil_div(lanes, period), false};
}

Analysis solve(const Kernel& k, Device device) noexcept {
    Analysis a;
    a.spill_violation = k.lmem_bytes || k.stack_bytes || k.spill_store_bytes || k.spill_load_bytes;
    a.status = validate(k, device);
    if (a.status != Status::ok) return a;
    residency(k, device.arch, a);
    if (k.smem_bytes) a.banking = shared_read(k.block_threads, k.stride_words);
    roofline(k, device, a);
    return a;
}

} // namespace smocc
