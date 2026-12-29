#include "prefill_split/solver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace ps = prefill_split;

namespace {

constexpr std::size_t layer_count = 40;
constexpr std::uint32_t expert_count = 64;
constexpr std::uint64_t weight_bytes = 4 * 1024 * 1024;
constexpr std::uint32_t seed = 20261229;

struct Input {
    std::array<ps::Expert, expert_count> experts{};
    std::size_t count{};

    std::span<const ps::Expert> active() const {
        return {experts.data(), count};
    }
};

using Chunk = std::array<Input, layer_count>;

Chunk generate(std::uint32_t tokens) {
    Chunk chunk{};
    std::uint32_t state = seed;
    const auto draw = [&state]() {
        state = 1664525u * state + 1013904223u;
        return state >> 8;
    };
    for (auto& input : chunk) {
        std::array<std::uint32_t, expert_count> counts{};
        for (std::uint32_t token = 0; token < tokens; ++token) {
            std::uint32_t previous = expert_count;
            for (int route = 0; route < 2; ++route) {
                // Half the draws favor a hot group. Resample collisions and
                // saturated experts across the whole pool.
                auto id = draw() % 2 == 0 ? draw() % 12 : draw() % expert_count;
                while (id == previous || counts[id] == ps::max_tokens) {
                    id = draw() % expert_count;
                }
                ++counts[id];
                previous = id;
            }
        }
        for (std::uint32_t id = 0; id < expert_count; ++id) {
            if (counts[id] != 0) {
                input.experts[input.count++] = {id, counts[id], weight_bytes};
            }
        }
    }
    return chunk;
}

struct Totals {
    ps::Ticks makespan{};
    std::size_t offloaded{};
    std::size_t peak{};
    bool operator==(const Totals&) const = default;
};

template<class Solve>
void measure(std::uint32_t tokens, const char* name, const Chunk& chunk,
             ps::Ticks baseline, std::size_t active, Solve solve,
             const ps::Workspace* workspace = nullptr) {
    const auto run = [&]() {
        Totals totals;
        for (const auto& input : chunk) {
            const ps::Layer layer(input.active());
            const auto plan = solve(layer);
            if (plan.status != ps::Status::ok) {
                std::fprintf(stderr, "%s failed, status %d\n", name, static_cast<int>(plan.status));
                std::exit(EXIT_FAILURE);
            }
            totals.makespan += plan.timing.makespan_ticks;
            totals.offloaded += plan.cpu_count;
            if (workspace) {
                totals.peak = std::max(totals.peak, workspace->peak_states());
            }
        }
        return totals;
    };
    const auto reference = run();
    std::array<double, 7> samples{};
    for (auto& us : samples) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = run();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        us = std::chrono::duration<double, std::micro>(elapsed).count() / layer_count;
        if (result != reference) {
            std::fputs("Inconsistent benchmark result\n", stderr);
            std::exit(EXIT_FAILURE);
        }
    }
    std::sort(samples.begin(), samples.end());
    const double fraction = static_cast<double>(reference.offloaded) / static_cast<double>(active);
    const double speedup = static_cast<double>(baseline) / static_cast<double>(reference.makespan);
    std::printf("%4u  %-10s %10.3f  %8.4f  %7.3fx  %10zu\n", static_cast<unsigned>(tokens),
                name, samples[samples.size() / 2], fraction, speedup, reference.peak);
}

} // namespace

int main() {
    ps::Workspace workspace;
    std::puts("40 layers, top-2, 64 RAM experts, 4 MiB each, 1000 ns/tick, seed 20261229");
    std::puts("   T  solver        us/layer  CPU frac   speedup   peak states");
    for (std::uint32_t tokens = 64; tokens <= 4096; tokens *= 2) {
        const auto chunk = generate(tokens);
        ps::Ticks baseline = 0;
        std::size_t active = 0;
        for (const auto& input : chunk) {
            baseline += ps::Layer(input.active()).threshold(0).timing.makespan_ticks;
            active += input.count;
        }
        measure(tokens, "theta=32", chunk, baseline, active,
                [](const ps::Layer& layer) { return layer.threshold(32); });
        measure(tokens, "greedy", chunk, baseline, active,
                [](const ps::Layer& layer) { return layer.greedy(); });
        measure(tokens, "optimal", chunk, baseline, active,
                [&workspace](const ps::Layer& layer) { return layer.optimal(workspace); }, &workspace);
    }
}
