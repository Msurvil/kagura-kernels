// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace smocc {

enum class Arch { sm_86, sm_89, sm_120 };
std::string_view name(Arch arch) noexcept;
std::optional<Arch> parse_arch(std::string_view text) noexcept;

// Resource counts common to the three supported SMs, except for block slots.
struct Limits {
    static constexpr unsigned warp_size = 32;
    static constexpr unsigned warps_per_sm = 48;
    static constexpr unsigned max_threads_per_block = 1024;
    static constexpr unsigned max_registers_per_thread = 255;
    static constexpr unsigned registers_per_sm = 65536;
    static constexpr unsigned partitions = 4;
    static constexpr unsigned register_quantum = 256;
    static constexpr unsigned smem_per_sm = 100 * 1024;
    static constexpr unsigned reserved_smem = 1024;
    static constexpr unsigned smem_quantum = 128;
    static constexpr unsigned banks = 32;
    static constexpr unsigned blocks_per_sm(Arch arch) noexcept {
        switch (arch) {
        case Arch::sm_86: return 16;
        case Arch::sm_89:
        case Arch::sm_120: return 24;
        }
        return 0;
    }
};

// These three performance parameters are board-specific, even within an arch.
struct Device {
    Arch arch;
    std::uint64_t l2_bytes;
    std::uint64_t bandwidth_bytes_per_s;
    std::uint64_t tensor_flops_per_s;
};

constexpr Device preset(Arch arch) noexcept {
    constexpr std::uint64_t mib = 1ULL << 20;
    switch (arch) {
    case Arch::sm_86:  return {arch, 6 * mib, 936'000'000'000, 142'000'000'000'000};
    case Arch::sm_89:  return {arch, 72 * mib, 1'008'000'000'000, 330'000'000'000'000};
    case Arch::sm_120: return {arch, 96 * mib, 1'792'000'000'000, 419'000'000'000'000};
    }
    return {arch, 0, 0, 0};
}

struct Kernel {
    std::uint32_t registers_per_thread{};
    std::uint32_t block_threads{};
    std::uint64_t smem_bytes{}; // per block, static + dynamic, excludes driver reserve
    std::uint64_t lmem_bytes{}; // per thread
    std::uint64_t read_bytes{}; // traffic and FLOPs cover the same interval
    std::uint64_t write_bytes{};
    std::uint64_t flops{};

    std::uint32_t stride_words{1}; // per lane, 32-bit shared-memory reads
    std::uint32_t barriers{};
    std::uint64_t stack_bytes{};
    std::uint64_t spill_store_bytes{};
    std::uint64_t spill_load_bytes{};
    std::optional<std::uint64_t> working_set_bytes{}; // distinct bytes, defaults to traffic
};

enum class Status {
    ok, invalid_device, invalid_threads, invalid_registers, invalid_smem,
    invalid_barriers, register_block_limit, traffic_overflow
};
enum class Bound { unavailable, idle, memory, tensor, balanced };
std::string_view name(Status status) noexcept;
std::string_view name(Bound bound) noexcept;

struct Banking {
    unsigned banks_used{};
    unsigned conflict_degree{}; // maximum distinct words in one bank
    bool broadcast{};
};

// Analyze the first warp of a block, including partial warps.
Banking shared_read(unsigned lanes, std::uint32_t stride_words) noexcept;

struct Analysis {
    Status status{Status::ok};
    bool spill_violation{};
    unsigned warps_per_block{};
    unsigned registers_per_warp{};
    unsigned registers_per_block{};
    unsigned smem_allocated_per_block{};
    unsigned block_limit_warps{};
    unsigned block_limit_registers{}; // resource limits clipped to available block slots
    unsigned block_limit_smem{};
    unsigned block_limit_barriers{};
    unsigned active_blocks_per_sm{};
    unsigned active_warps_per_sm{};
    double occupancy_pct{};
    Banking banking{};

    std::uint64_t traffic_bytes{};
    std::uint64_t working_set_bytes{};
    bool l2_fit{};
    double l2_pressure{}; // working set / L2 capacity
    std::uint64_t l2_excess_bytes{};
    std::optional<double> flops_per_byte{}; // undefined at zero traffic
    Bound bound{Bound::unavailable};
    double min_seconds{};
    double attainable_flops_per_s{};
    double sol_pct{}; // percent of tensor peak
};

[[nodiscard]] Analysis solve(const Kernel& kernel, Device device = preset(Arch::sm_86)) noexcept;

} // namespace smocc
