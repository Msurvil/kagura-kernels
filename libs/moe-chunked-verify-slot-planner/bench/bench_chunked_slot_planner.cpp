#include "moe/chunked_slot_planner.hpp"
#include "moe/reclaim.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>

namespace {

using namespace moe;
constexpr std::size_t layer_count = 8;
constexpr std::size_t step_count = 8192;
constexpr std::size_t expert_count = 128;
constexpr std::size_t core_count = 12;
constexpr std::size_t cpu_count = 4;
constexpr std::size_t fixed_count = core_count + cpu_count;
constexpr std::size_t dynamic_count = expert_count - fixed_count;
constexpr std::size_t hot_count = 8;
constexpr std::size_t timed_slots = 16;

// Draw distinct experts per token, with a small shared working set and a
// long tail. No step is explicitly forced to fit or overflow a given S.
std::vector<Batch> synthetic_trace() {
    std::mt19937 rng(2026);
    std::vector<Batch> trace(step_count * layer_count);
    for (std::size_t step = 0; step < step_count; ++step) {
        const auto tokens = 5 + rng() % 4;
        const auto k = 6 + rng() % 3;
        for (std::size_t l = 0; l < layer_count; ++l) {
            auto& batch = trace[step * layer_count + l];
            batch.tokens = tokens;
            batch.top_k = k;
            const auto base = (step / 32 + 17 * l) % dynamic_count;
            for (std::size_t t = 0; t < tokens; ++t) {
                std::array<bool, expert_count> used{};
                for (std::size_t r = 0; r < k; ++r) {
                    std::size_t id;
                    do {
                        if (rng() % 100 < 5) {
                            id = fixed_count + rng() % dynamic_count;
                        } else {
                            id = rng() % (fixed_count + hot_count);
                            if (id >= fixed_count) {
                                id = fixed_count + (base + id - fixed_count) % dynamic_count;
                            }
                        }
                    } while (used[id]);
                    used[id] = true;
                    batch.expert_ids[t][r] = static_cast<ExpertId>(id);
                }
            }
        }
    }
    return trace;
}

template<class Run>
void measure(const char* label, Run run) {
    using Clock = std::chrono::steady_clock;
    auto checksum = run(); // warm up before timing
    std::array<double, 5> samples;
    for (auto& ns : samples) {
        const auto begin = Clock::now();
        checksum += run();
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - begin);
        ns = elapsed.count() / static_cast<double>(step_count * layer_count);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << label << ": " << std::fixed << std::setprecision(1) << samples[2]
              << " ns/layer (checksum " << checksum << ")\n";
}

void benchmark(std::span<const Batch> trace, Placement placement) {
    Batch cold{8, 8};
    ExpertId expert = 0;
    for (auto& row : cold.expert_ids) {
        for (auto& id : row) {
            id = expert++;
        }
    }
    std::array<Resident, timed_slots> storage;
    Plan plan;
    std::cout << "Median of 5 runs, " << trace.size() << " layer calls/run, S=" << timed_slots << '\n';
    measure("64 unique cold, plan only", [&] {
        DynamicCache cache(storage);
        std::uint64_t checksum = 0;
        for (std::size_t i = 0; i < trace.size(); ++i) {
            if (plan_layer(cold, {}, cache, plan) != Status::ok) {
                std::abort();
            }
            checksum += plan.wave_count() + plan.wave(i % 4)[i % timed_slots].expert;
        }
        return checksum;
    });
    measure("Wide synthetic trace, plan + LRU commit", [&] {
        std::uint64_t checksum = 0;
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            DynamicCache cache(storage);
            for (std::size_t i = layer; i < trace.size(); i += layer_count) {
                if (plan_layer(trace[i], placement, cache, plan) != Status::ok) {
                    std::abort();
                }
                checksum += plan.miss_count() + plan.wave_count() + plan.wave(0).front().expert;
                cache.commit(plan);
            }
        }
        return checksum;
    });
}

} // namespace

int main() {
    std::array<moe::Slot, expert_count> core;
    core.fill(moe::no_slot);
    for (std::size_t i = 0; i < core_count; ++i) {
        core[i] = i;
    }
    std::array<std::uint8_t, expert_count> cpu{};
    std::fill_n(cpu.begin() + core_count, cpu_count, 1);
    std::array<moe::Placement, layer_count> layers;
    layers.fill({core, cpu});
    const auto trace = synthetic_trace();
    benchmark(trace, layers.front());

    constexpr auto mib = 1024u * 1024u;
    constexpr moe::MemoryBudget budget{30, 8 * mib, 16 * mib};
    std::array<std::size_t, 15> sweep;
    for (std::size_t i = 0; i < sweep.size(); ++i) {
        sweep[i] = budget.baseline_slots - i;
    }
    const auto analysis = moe::analyze_trace(trace, layers, sweep, budget);
    std::cout << "\nSynthetic M=5..8, top_k=6..8, " << step_count << " steps x " << layer_count
              << " layers, 12 core, 4 CPU, seed 2026\n"
              << "Minimum S for >=99% single-wave steps is " << analysis.slots_for_99_percent
              << ", for 100% it is " << analysis.slots_for_all_steps << ".\n"
              << "8 MiB/dynamic slot, 16 MiB/core expert. Waves are per-step layer maxima.\n"
              << " S   single %   max     mean   cold loads   MiB/layer   +core/layer\n";
    for (const auto& r : analysis.rows) {
        std::cout << std::setw(2) << r.slots
                  << std::setw(11) << std::setprecision(3) << r.single_wave_percent()
                  << std::setw(6) << r.max_waves
                  << std::setw(9) << std::setprecision(5) << r.mean_waves
                  << std::setw(13) << r.cold_loads
                  << std::setw(12) << std::setprecision(0) << r.freed_mib_per_layer()
                  << std::setw(14) << r.extra_core_per_layer << '\n';
    }
}
