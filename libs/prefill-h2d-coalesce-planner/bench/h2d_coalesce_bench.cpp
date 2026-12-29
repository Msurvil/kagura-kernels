#include "prefill_h2d/planner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>

namespace {

namespace h2d = prefill_h2d;
constexpr std::size_t max_experts = 96;
constexpr std::uint64_t slot_bytes = 256 * 1024;
constexpr h2d::HostArena arena{0x100000000, 64 * 1024 * 1024};
constexpr h2d::DmaCostModel model{10.0, 24.0};
constexpr h2d::PlanOptions options{64 * 1024, 4 * 1024 * 1024, model};
constexpr int iterations = 2000;
constexpr int samples = 9;

using Slots = std::array<h2d::ExpertSlot, max_experts>;

Slots make_slots(std::size_t count) {
    Slots slots{};
    std::mt19937 random{731};
    auto address = arena.host_addr;
    for (std::size_t i = 0; i < count; ++i) {
        const auto gap_pages = i % 24 == 0 ? 32 : random() % 9;
        if (i != 0) {
            address += gap_pages * h2d::page_bytes;
        }
        slots[i] = {i, address, slot_bytes, (count - 1 - i) * slot_bytes};
        address += slot_bytes;
    }
    // Explicit shuffle makes the same input across standard library implementations.
    for (std::size_t i = count; i > 1; --i) {
        std::swap(slots[i - 1], slots[random() % i]);
    }
    return slots;
}

bool benchmark(std::size_t count) {
    const auto slots = make_slots(count);
    const auto active = std::span{slots}.first(count);
    std::array<h2d::WorkspaceEntry, max_experts> work;
    std::array<h2d::DmaOp, max_experts> ops;
    std::array<h2d::ScatterRemap, 2 * max_experts> remaps;
    const auto run = [&] { return h2d::plan(arena, active, options, work, ops, remaps); };
    auto result = run();
    if (!result || result.requested_bytes != count * slot_bytes) {
        return false;
    }
    for (int i = 0; i < 128; ++i) {
        result = run();
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    std::array<double, samples> times{};
    for (auto& sample : times) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            result = run();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        sample = std::chrono::duration<double, std::micro>(elapsed).count() / iterations;
    }
    if (!result) {
        return false;
    }
    std::sort(times.begin(), times.end());
    const double latency = times[samples / 2];
    const double naive = model.transfer_time_us(count, count * slot_bytes);
    const double planned = model.transfer_time_us(result.dma_count, result.dma_bytes);
    const double ratio = static_cast<double>(count) / static_cast<double>(result.dma_count);
    std::printf("%7zu %5zu %8.2f %10.2f %9.3f %10.2f %10.2f %10.2f %9.2f\n",
                count, static_cast<std::size_t>(result.dma_count), ratio, 100 * (1 - 1 / ratio),
                latency, static_cast<double>(count) / latency, naive, planned,
                100 * (1 - planned / naive));
    return true;
}

}  // namespace

int main() {
    std::printf("256 KiB/slot, 64 KiB gap limit, 4 MiB cap, %.0f us/submit, %.0f GB/s\n",
                model.t_submit_us, model.pcie_gbps);
    std::printf("Median of %d samples, %d plans/sample. PCIe times are modeled.\n",
                samples, iterations);
    std::puts("experts  dmas  ratio_x  reduced_%   plan_us   Mslots/s   naive_us planned_us   saved_%");
    for (std::size_t count = 8; count <= max_experts; count += 8) {
        if (!benchmark(count)) {
            std::fprintf(stderr, "planning failed for %zu experts\n", count);
            return 1;
        }
    }
}
