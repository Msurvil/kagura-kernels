#include "vision_plan/planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using namespace vision_plan;
using Clock = std::chrono::steady_clock;

constexpr std::size_t images = 4096;
constexpr std::size_t batches = 512;
constexpr Residency target{224, 32};

struct Request {
    VisionPeak peak;
    unsigned text_turns;
};

using Trace = std::array<Request, images>;

Trace make_trace() {
    std::mt19937 engine(0x149ee221u);
    Trace trace{};
    for (auto& request : trace) {
        const auto activation = 308u + static_cast<unsigned>(engine() % 717);
        const auto gap = engine() % 4 == 0 ? 3u : 1u;
        request = {{512, activation}, gap};
    }
    trace.back().text_turns = 3;
    return trace;
}

struct Metrics {
    std::uint64_t peak_mib{};
    std::uint64_t sum_active_mib{};
    std::uint64_t released_mib{};
    std::uint64_t restored_mib{};
    unsigned shrinks{};
    unsigned regrows{};
    unsigned pages{};
    unsigned slots{};
};

void require(bool valid) {
    if (!valid) {
        std::fputs("Benchmark trace or budget invariant failed.\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

// Save the exact pre-image states so only begin_vision runs inside the timer.
Metrics replay(const Config& config, const Trace& trace, std::vector<DualWorkloadPlanner>& states) {
    auto result = DualWorkloadPlanner::create(config, target, {512, 1024});
    require(result.status.ok());
    auto& planner = *result.planner;
    Metrics metrics{};
    states.reserve(trace.size());
    for (const auto& request : trace) {
        states.push_back(planner);
        const auto plan = planner.begin_vision(request.peak);
        require(plan.status.ok() && planner.activate_vision().ok());
        const auto active = planner.snapshot().total_mib();
        require(active <= config.hard_ceiling_mib);
        metrics.peak_mib = std::max(metrics.peak_mib, active);
        metrics.sum_active_mib += active;
        metrics.released_mib += plan.freed_mib;
        metrics.shrinks += plan.freed_mib != 0;
        metrics.pages += plan.kv_pages_to_offload;
        metrics.slots += plan.dyn_slots_to_shrink;
        require(planner.finish_vision().ok());
        for (unsigned t = 0; t < request.text_turns; ++t) {
            const auto growth = planner.text_turn();
            require(growth.status.ok() && growth.kv_page_delta >= 0 && growth.dyn_slot_delta >= 0);
            const auto restored = growth.kv_page_delta * config.kv_page_mib
                                  + growth.dyn_slot_delta * config.dyn_slot_mib;
            metrics.restored_mib += static_cast<unsigned>(restored);
            metrics.regrows += restored > 0;
        }
    }
    require(planner.snapshot().resident == target && metrics.released_mib == metrics.restored_mib);
    return metrics;
}

void measure(const Trace& trace, unsigned delay) {
    const Config config{{12288, 5120, 768, 1024}, 12, 80, 96, 12, max_ceiling_mib, delay};
    std::vector<DualWorkloadPlanner> states;
    const auto metrics = replay(config, trace, states);
    auto work = states;
    std::array<double, batches> timings{};
    std::uint64_t checksum = 0;
    for (auto& ns : timings) {
        work = states;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < images; ++i) {
            checksum += work[i].begin_vision(trace[i].peak).freed_mib;
        }
        const auto elapsed = Clock::now() - start;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / images;
    }
    require(checksum == metrics.released_mib * batches);
    std::sort(timings.begin(), timings.end());
    const auto median = (timings[batches / 2 - 1] + timings[batches / 2]) * 0.5;
    const auto percent = 100.0 / config.hard_ceiling_mib;
    std::printf("delay=%u  median=%.2f ns/solve  %.2f M solves/s\n", delay, median, 1000.0 / median);
    std::printf("  active VRAM peak=%.4f%%  mean=%.4f%%\n",
                static_cast<double>(metrics.peak_mib) * percent,
                static_cast<double>(metrics.sum_active_mib) * percent / images);
    std::printf("  shrinks=%u  regrows=%u  offloaded pages=%u  removed slots=%u\n",
                metrics.shrinks, metrics.regrows, metrics.pages, metrics.slots);
    std::printf("  released=%llu MiB  restored=%llu MiB\n",
                static_cast<unsigned long long>(metrics.released_mib),
                static_cast<unsigned long long>(metrics.restored_mib));
}

} // namespace

int main() {
    const auto trace = make_trace();
    std::printf("%zu images per trace, %zu timed batches\n", images, batches);
    measure(trace, 0);
    measure(trace, 1);
}
