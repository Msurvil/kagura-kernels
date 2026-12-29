#include "wave_split/latency.hpp"
#include "wave_split/planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>

namespace {

using namespace wave_split;

constexpr std::size_t layers = 32;
constexpr std::size_t passes = 16;
constexpr std::size_t trials = 5;
constexpr std::array strategies{Algorithm::token_order, Algorithm::frequency, Algorithm::set_cover};
constexpr std::array names{"token_order", "frequency", "set_cover"};
constexpr std::array<ExpertId, 8> pinned{0, 1, 2, 3, 4, 5, 6, 7};
using Routes = std::array<std::array<ExpertId, 8 * 16>, layers>;
using Round = std::array<Batch, layers>;

// Rejection sampling keeps every row unique. Reuse the same rows at every ceiling.
Round generate(Routes& data, std::size_t m, std::size_t k) {
    std::mt19937 rng(static_cast<unsigned>(7901 + 100 * k + m));
    Round batches;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        auto routes = std::span(data[layer]).first(m * k);
        for (std::size_t t = 0; t < m; ++t) {
            std::array<bool, 128> seen{};
            for (auto& id : routes.subspan(t * k, k)) {
                do {
                    id = static_cast<ExpertId>(rng() % seen.size());
                } while (seen[id]);
                seen[id] = true;
            }
        }
        batches[layer] = {routes, m, k, pinned};
    }
    return batches;
}

struct Metrics {
    double plan_ns = 0;
    double round_ns = 0;
    std::size_t waves = 0;
    std::size_t reloads = 0;
    std::size_t fetches = 0;

    void add(Metrics sample) {
        plan_ns += sample.plan_ns;
        round_ns += sample.round_ns;
        waves += sample.waves;
        reloads += sample.reloads;
        fetches += sample.fetches;
    }
};

Metrics measure(const Round& batches, std::size_t slots, Algorithm algorithm) {
    Planner planner;
    Metrics result;
    for (const auto& batch : batches) {
        const auto plan = planner.split(batch, slots, algorithm);
        const auto estimate = estimate_layer(plan);
        if (!estimate) {
            std::abort();
        }
        result.round_ns += estimate->total_ns;
        result.waves += plan.waves.size();
        result.reloads += plan.reloads();
        result.fetches += plan.fetches;
    }

    using Clock = std::chrono::steady_clock;
    std::array<double, trials> samples;
    for (auto& sample : samples) {
        std::size_t checksum = 0;
        const auto begin = Clock::now();
        for (std::size_t pass = 0; pass < passes; ++pass) {
            for (const auto& batch : batches) {
                const auto plan = planner.split(batch, slots, algorithm);
                checksum += plan.waves.size() + plan.fetches;
            }
        }
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - begin);
        if (checksum != passes * (result.waves + result.fetches)) {
            std::abort();
        }
        sample = elapsed.count() / (passes * layers);
    }
    std::sort(samples.begin(), samples.end());
    result.plan_ns = samples[trials / 2];
    return result;
}

using Comparison = std::array<Metrics, strategies.size()>;

void reduction(std::size_t baseline, std::size_t current) {
    if (baseline == 0) {
        std::printf("n/a");
    } else {
        std::printf("%.2f", 100.0 * (1.0 - static_cast<double>(current) / static_cast<double>(baseline)));
    }
}

void report(const Comparison& results, std::size_t k, std::size_t m,
            std::size_t slots, std::size_t rounds) {
    const double count = static_cast<double>(rounds * layers);
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& value = results[i];
        if (rounds == 1) {
            std::printf("%zu,%zu,%zu,", m, k, slots);
        } else {
            std::printf("all,%zu,all,", k);
        }
        const double ns = value.plan_ns / static_cast<double>(rounds);
        std::printf("%s,%.2f,%.3f,%.3f,%.3f,", names[i], ns, 1000.0 / ns,
                    static_cast<double>(value.waves) / count, static_cast<double>(value.reloads) / count);
        reduction(results[0].reloads, value.reloads);
        std::printf(",%.3f,", static_cast<double>(value.fetches) / count);
        reduction(results[0].fetches, value.fetches);
        std::printf(",%.2f\n", value.round_ns / (1000.0 * static_cast<double>(rounds)));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool full = argc == 2 && std::string_view(argv[1]) == "--csv";
    if (argc > 1 && !full) {
        std::fprintf(stderr, "Usage: wave_split_bench [--csv]\n");
        return 1;
    }
    std::puts("M,K,dyn_vram,algorithm,plan_ns_per_layer,Mlayers_per_s,waves_per_layer,"
              "reloads_per_layer,reload_reduction_pct,fetches_per_layer,fetch_reduction_pct,modeled_round_us");
    for (const auto k : {8u, 16u}) {
        Comparison totals{};
        std::size_t rounds = 0;
        for (std::size_t m = 1; m <= max_tokens; ++m) {
            Routes data;
            const auto batches = generate(data, m, k);
            for (std::size_t slots = 12; slots <= 32; ++slots) {
                Comparison results{};
                for (std::size_t i = 0; i < strategies.size(); ++i) {
                    results[i] = measure(batches, slots, strategies[i]);
                    totals[i].add(results[i]);
                }
                ++rounds;
                if (full || (m == 5 && slots >= 22 && slots <= 24)) {
                    report(results, k, m, slots, 1);
                }
            }
        }
        if (!full) {
            report(totals, k, 0, 0, rounds);
        }
    }
}
