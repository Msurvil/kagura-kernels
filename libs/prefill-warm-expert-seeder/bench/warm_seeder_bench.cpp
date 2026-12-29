#include "warm_seeder/replay.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace ws = warm_seeder;
using Clock = std::chrono::steady_clock;

constexpr std::size_t layers = 40;
constexpr std::size_t tokens = 2048;
constexpr std::size_t experts = 128;
constexpr std::size_t top_k = 4;
constexpr std::size_t budget = 480;
constexpr std::size_t trials = 51;
constexpr std::size_t warmups = 5;
constexpr std::array gates{0.4f, 0.3f, 0.2f, 0.1f};
using Selection = std::array<ws::ExpertId, top_k>;

// Shift half of each layer's active set for the end of prefill and decode.
Selection route(std::mt19937& random, std::size_t layer, bool shifted) {
    const auto width = 8 + 2 * (layer % 5);
    const auto start = layer * 17 + (shifted ? width / 2 : 0);
    Selection ids{};
    for (auto it = ids.begin(); it != ids.end(); ++it) {
        do {
            const auto draw = random() % 64;
            if (draw < 8) {
                *it = static_cast<ws::ExpertId>(random() % 4);
            } else if (draw == 8) {
                *it = static_cast<ws::ExpertId>(4 + random() % (experts - 4));
            } else {
                *it = static_cast<ws::ExpertId>(4 + (start + random() % width) % (experts - 4));
            }
        } while (std::find(ids.begin(), it, *it) != it);
    }
    return ids;
}

double micros(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - begin).count();
}

double median(std::array<double, trials> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

void report(const char* name, const ws::ReplayStats& stats) {
    std::cout << name << "  hit=" << 100 * stats.hit_rate() << "%  misses=" << stats.misses
              << "  first_touch_misses=" << stats.cold_misses << "  steps_to_steady=";
    if (stats.steps_to_steady) {
        std::cout << *stats.steps_to_steady;
    } else {
        std::cout << "unreached";
    }
    std::cout << '\n';
}
} // namespace

int main() {
    std::mt19937 random(20261229);
    std::vector<Selection> prefill;
    prefill.reserve(layers * tokens);
    for (std::size_t pos = 0; pos < tokens; ++pos) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            prefill.push_back(route(random, layer, pos >= tokens - 192));
        }
    }
    std::vector<ws::ExpertId> decode;
    for (std::size_t step = 0; step < ws::replay_horizon; ++step) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            const auto ids = route(random, layer, true);
            decode.insert(decode.end(), ids.begin(), ids.end());
        }
    }

    ws::Histogram histogram(layers, experts, tokens, ws::Weighting::exponential(48));
    const ws::WarmSeeder seeder(experts,
        std::vector<ws::LayerLimits>(layers, ws::LayerLimits{8, 16, {0, 1, 2, 3}}));
    std::array<double, trials> accumulation{}, selection{}, total{};
    ws::SeedPlan plan;
    for (std::size_t run = 0; run < warmups + trials; ++run) {
        const auto start = Clock::now();
        histogram.clear();
        for (std::size_t pos = 0; pos < tokens; ++pos) {
            for (std::size_t layer = 0; layer < layers; ++layer) {
                if (!histogram.add(layer, {pos, prefill[pos * layers + layer], gates})) {
                    throw std::runtime_error("invalid benchmark route");
                }
            }
        }
        const auto scored = Clock::now();
        auto next = seeder.global(histogram, budget);
        const auto seeded = Clock::now();
        if (run == 0) {
            std::size_t count = 0;
            for (const auto& row : next) {
                count += row.size();
            }
            if (count != budget) {
                throw std::runtime_error("benchmark plan did not fill the budget");
            }
            plan = std::move(next);
        } else if (plan != next) {
            throw std::runtime_error("inconsistent seed plans");
        }
        if (run >= warmups) {
            accumulation[run - warmups] = micros(start, scored);
            selection[run - warmups] = micros(scored, seeded);
            total[run - warmups] = micros(start, seeded);
        }
    }

    const auto results = ws::replay(seeder, histogram, plan, {top_k, decode});
    std::cout << std::fixed << std::setprecision(2)
              << layers << " layers x " << tokens << " tokens x " << experts
              << " experts, top_k=" << top_k << ", budget=" << budget << '\n'
              << "median of " << trials << " runs, " << warmups << " warmups\n"
              << "accumulation_us=" << median(accumulation)
              << "  million_layer_routes_per_s=" << layers * tokens / median(accumulation)
              << "  seeding_us=" << median(selection) << "  combined_us=" << median(total)
              << "\nfirst " << results.cold.steps << " decode steps, "
              << results.cold.requests << " requests\n";
    report("cold     ", results.cold);
    report("frequency", results.frequency);
    report("weighted ", results.weighted);
    std::cout << "weighted hit-rate gain (percentage points) vs cold="
              << 100 * (results.weighted.hit_rate() - results.cold.hit_rate())
              << "  vs frequency="
              << 100 * (results.weighted.hit_rate() - results.frequency.hit_rate()) << '\n';
}
