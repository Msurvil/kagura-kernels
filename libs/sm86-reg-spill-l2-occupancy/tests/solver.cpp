// SPDX-License-Identifier: MIT
#include "check.hpp"

#include <smocc/solver.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <random>

namespace {
using namespace smocc;
constexpr auto max64 = (std::numeric_limits<std::uint64_t>::max)();
constexpr std::array targets{Arch::sm_86, Arch::sm_89, Arch::sm_120};

// All quantities in these comparisons are nonnegative finite doubles.
constexpr bool near(double x, double y) {
    const auto a = std::bit_cast<std::uint64_t>(x);
    const auto b = std::bit_cast<std::uint64_t>(y);
    return (a > b ? a - b : b - a) <= 4;
}
static_assert(near(1.0, 1.0 + std::numeric_limits<double>::epsilon()));

void occupancy() {
    for (auto arch : targets) {
        CHECK(parse_arch(name(arch)) == arch);
        const auto d = preset(arch);
        const unsigned slots = arch == Arch::sm_86 ? 16 : 24;
        for (auto threads : {1U, 31U, 32U}) {
            auto a = solve({0, threads}, d);
            CHECK(a.active_blocks_per_sm == slots);
            CHECK(a.active_warps_per_sm == slots);
            CHECK(near(a.occupancy_pct, 100.0 * slots / 48));
        }
        CHECK(solve({8, 33}, d).active_warps_per_sm == 2 * slots);
        CHECK(solve({32, 96}, d).active_warps_per_sm == 48);
        CHECK(solve({32, 1024}, d).active_warps_per_sm == 32);
        Kernel k{16, 64};
        k.barriers = 3;
        auto a = solve(k, d);
        CHECK(a.active_blocks_per_sm == (arch == Arch::sm_120 ? 8 : slots));
        CHECK(a.status == Status::ok);
    }
    CHECK(!parse_arch("sm_80"));
}

void registers() {
    CHECK(solve({0, 32}).registers_per_block == 0);
    CHECK(solve({1, 33}).registers_per_block == 512);
    CHECK(solve({32, 256}).registers_per_warp == 1024);
    CHECK(solve({33, 256}).registers_per_warp == 1280);
    CHECK(solve({40, 256}).active_blocks_per_sm == 6);
    const auto a = solve({41, 96});
    CHECK(a.registers_per_warp == 1536);
    CHECK(a.registers_per_block == 4608);
    CHECK(a.block_limit_registers == 13);
    CHECK(a.active_warps_per_sm == 39);
    CHECK(a.occupancy_pct == 81.25);
    CHECK(solve({128, 256}).active_blocks_per_sm == 2);
    CHECK(solve({129, 256}).active_blocks_per_sm == 1);
    CHECK(solve({255, 256}).registers_per_block == 65536);
    CHECK(solve({255, 257}).status == Status::register_block_limit);
    CHECK(solve({64, 1024}).status == Status::ok);
    const auto impossible = solve({65, 1024, 0, 0, 1, 1, 100});
    CHECK(impossible.status == Status::register_block_limit);
    CHECK(impossible.active_blocks_per_sm == 0 && impossible.occupancy_pct == 0);
    CHECK(impossible.bound == Bound::unavailable && impossible.sol_pct == 0);
}

void shared_memory() {
    CHECK(solve({16, 64, 0}).smem_allocated_per_block == 1024);
    CHECK(solve({16, 64, 1}).smem_allocated_per_block == 1152);
    CHECK(solve({16, 64, 128}).smem_allocated_per_block == 1152);
    CHECK(solve({16, 64, 129}).smem_allocated_per_block == 1280);
    CHECK(solve({16, 64, 50176}).active_blocks_per_sm == 2);
    CHECK(solve({16, 64, 50177}).active_blocks_per_sm == 1);
    CHECK(solve({16, 64, 101376}).active_blocks_per_sm == 1);
    CHECK(solve({16, 64, 101377}).status == Status::invalid_smem);
    CHECK(solve({16, 64, max64}).status == Status::invalid_smem);
}

void banking() {
    CHECK(!shared_read(0, 4).banks_used);
    CHECK(!shared_read(1, 0).broadcast);
    CHECK(shared_read(128, 0).broadcast);
    CHECK(shared_read(32, 0).conflict_degree == 1);
    CHECK(shared_read(32, 0xffffffffU).conflict_degree == 1);
    CHECK(solve({1, 32}).banking.conflict_degree == 0);
    for (unsigned stride = 1; stride <= 256; ++stride) {
        for (unsigned threads = 1; threads <= 40; ++threads) {
            Kernel k{16, threads, 32768};
            k.stride_words = stride;
            const auto b = solve(k).banking;
            std::array<unsigned, 32> requests{};
            for (unsigned lane = 0; lane < std::min(threads, 32U); ++lane)
                ++requests[(lane * stride) % 32];
            CHECK(!b.broadcast);
            CHECK(b.conflict_degree == *std::max_element(requests.begin(), requests.end()));
            CHECK(b.banks_used == 32 - std::count(requests.begin(), requests.end(), 0U));
        }
    }
}

void spill_policy() {
    Kernel k{32, 256};
    CHECK(!solve(k).spill_violation);
    for (auto field : {&Kernel::lmem_bytes, &Kernel::stack_bytes,
                       &Kernel::spill_load_bytes, &Kernel::spill_store_bytes}) {
        k.*field = 1;
        CHECK(solve(k).spill_violation);
        CHECK(solve(k).active_warps_per_sm == 48);
        k.*field = max64;
        CHECK(solve(k).spill_violation);
        k.*field = 0;
    }
    k.block_threads = 0;
    k.lmem_bytes = 1;
    CHECK(solve(k).spill_violation);
}

void cache() {
    for (auto arch : targets) {
        auto d = preset(arch);
        Kernel k{32, 256, 0, 0, d.l2_bytes - 1, 1};
        auto a = solve(k, d);
        CHECK(a.l2_fit && a.l2_excess_bytes == 0 && a.l2_pressure == 1);
        ++k.write_bytes;
        a = solve(k, d);
        CHECK(!a.l2_fit && a.l2_excess_bytes == 1 && a.l2_pressure > 1);
        k.working_set_bytes = d.l2_bytes / 2;
        a = solve(k, d);
        CHECK(a.l2_fit && a.l2_pressure == 0.5);
        CHECK(a.traffic_bytes == d.l2_bytes + 1);
        k.working_set_bytes = max64;
        d.l2_bytes = max64 - 1;
        CHECK(!solve(k, d).l2_fit && solve(k, d).l2_excess_bytes == 1);
    }
}

void roofline() {
    constexpr Device d{Arch::sm_86, 1024, 100, 1000};
    Kernel k{32, 256};
    auto a = solve(k, d);
    CHECK(a.bound == Bound::idle && a.min_seconds == 0 && a.sol_pct == 0);
    CHECK(!a.flops_per_byte);
    k.flops = 1000;
    a = solve(k, d);
    CHECK(a.bound == Bound::tensor && a.sol_pct == 100 && a.min_seconds == 1);
    CHECK(!a.flops_per_byte && a.attainable_flops_per_s == 1000);
    k.read_bytes = 75;
    k.write_bytes = 25;
    a = solve(k, d);
    CHECK(a.bound == Bound::balanced && a.sol_pct == 100 && a.flops_per_byte == 10);
    k.flops = 250;
    a = solve(k, d);
    CHECK(a.bound == Bound::memory && a.sol_pct == 25 && a.attainable_flops_per_s == 250);
    k.flops = 0;
    a = solve(k, d);
    CHECK(a.bound == Bound::memory && a.sol_pct == 0 && a.flops_per_byte == 0);
    k.read_bytes = max64;
    k.write_bytes = 0;
    k.flops = max64;
    a = solve(k, d);
    CHECK(a.traffic_bytes == max64 && near(a.sol_pct, 10));
    CHECK(std::isfinite(a.min_seconds));
    constexpr Device large{Arch::sm_86, 1024, max64, max64};
    CHECK(solve(k, large).bound == Bound::balanced);
    --k.flops;
    CHECK(solve(k, large).bound == Bound::memory);
    k.read_bytes -= 2;
    CHECK(solve(k, large).bound == Bound::tensor);
    // Both products are close to 2^128. Their difference is exactly one.
    k.read_bytes = max64;
    const Device almost{Arch::sm_86, 1024, max64 - 1, max64 - 2};
    CHECK(solve(k, almost).bound == Bound::tensor);
}

void invalid_inputs() {
    CHECK(solve({0, 0}).status == Status::invalid_threads);
    CHECK(solve({32, 1025}).status == Status::invalid_threads);
    CHECK(solve({0xffffffffU, 1}).status == Status::invalid_registers);
    CHECK(solve({256, 1}).status == Status::invalid_registers);
    Kernel k{0, 32, 0, 0, max64, 1};
    CHECK(solve(k).status == Status::traffic_overflow);
    k.write_bytes = 0;
    k.barriers = 17;
    CHECK(solve(k).status == Status::invalid_barriers);
    k.barriers = 0;
    for (auto field : {&Device::l2_bytes, &Device::bandwidth_bytes_per_s, &Device::tensor_flops_per_s}) {
        Device d = preset(Arch::sm_86);
        d.*field = 0;
        CHECK(solve(k, d).status == Status::invalid_device);
    }
    CHECK(solve(k, {static_cast<Arch>(42), 1, 1, 1}).status == Status::invalid_device);
}

// Independent reference: admit blocks one at a time, distributing resident
// warps evenly, and test the busiest scheduler against its 16384 registers.
void parity() {
    std::mt19937_64 rng(120);
    for (auto arch : targets) {
        for (unsigned i = 0; i < 50000; ++i) {
            const unsigned r = static_cast<unsigned>(rng() % 256);
            const unsigned t = 1 + static_cast<unsigned>(rng() % 1024);
            Kernel k{r, t, i % 2 ? rng() % 101377 : 0, 0, rng() >> 1, rng() >> 1, rng()};
            k.barriers = static_cast<unsigned>(rng() % 5);
            const Device d{arch, 100000, rng() | 1, rng() | 1};
            const auto a = solve(k, d);
            const unsigned warps = 1 + (t - 1) / 32;
            const unsigned regs = ((r + 7) & ~7U) * 32;
            const auto smem = ((k.smem_bytes + 127) & ~127ULL) + 1024;
            unsigned blocks = 0;
            for (unsigned b = 1; b <= (arch == Arch::sm_86 ? 16U : 24U); ++b) {
                if (b * warps > 48 || ((b * warps + 3) / 4) * regs > 16384 ||
                    b * smem > 102400 || (arch == Arch::sm_120 && b * k.barriers > 24))
                    break;
                blocks = b;
            }
            CHECK(a.active_blocks_per_sm == blocks);
            CHECK(a.active_warps_per_sm == blocks * warps);
            CHECK(a.smem_allocated_per_block == smem && a.registers_per_block == warps * regs);
            if (!blocks) continue;
            CHECK(a.status == Status::ok);
            const long double intensity = static_cast<long double>(k.flops) / (k.read_bytes + k.write_bytes);
            const long double rate = std::min<long double>(d.tensor_flops_per_s,
                                                           d.bandwidth_bytes_per_s * intensity);
            CHECK(near(a.attainable_flops_per_s, static_cast<double>(rate)));
            CHECK(near(a.sol_pct, static_cast<double>(rate * 100 / d.tensor_flops_per_s)));
            CHECK(a.sol_pct >= 0 && a.sol_pct <= 100);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string_view test = argv[1];
    if (test == "occupancy") occupancy();
    else if (test == "registers") registers();
    else if (test == "shared_memory") shared_memory();
    else if (test == "banking") banking();
    else if (test == "spill_policy") spill_policy();
    else if (test == "cache") cache();
    else if (test == "roofline") roofline();
    else if (test == "invalid_inputs") invalid_inputs();
    else if (test == "parity") parity();
    else return 1;
}
