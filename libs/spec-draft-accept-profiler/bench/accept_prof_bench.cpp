#include "spec_draft/model.hpp"
#include "spec_draft/profiler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace spec_draft;

namespace {

constexpr std::size_t round_count = 240'000;
constexpr std::size_t block = 10'000;
constexpr std::uint64_t baseline_us = 1000;
constexpr std::uint64_t draft_us = 65;

constexpr std::uint64_t verify_us(std::size_t k) {
    return baseline_us + 15 * k + 2 * k * k;
}

std::vector<Round> workload() {
    struct Domain {
        std::string_view name;
        unsigned per_thousand;
    };
    constexpr std::array domains{Domain{"prose", 830}, Domain{"code", 320},
                                 Domain{"technical", 550}, Domain{"template", 940}};
    std::mt19937 rng(73214);
    std::vector<Round> rounds;
    rounds.reserve(round_count);
    for (std::size_t i = 0; i < round_count; ++i) {
        const auto& domain = domains[i / block % domains.size()];
        const std::size_t k = 4 + rng() % 9;
        std::size_t a = 0;
        while (a < k && rng() % 1000 < domain.per_thousand) ++a;
        rounds.push_back({k, a, draft_us * k, verify_us(k), 10 + rng() % 11,
                          (k - a) * 4, domain.name});
    }
    return rounds;
}

void profile(RoundProfiler& profiler, std::span<const Round> rounds) {
    for (const auto& r : rounds) {
        if (profiler.ingest(r) != Status::ok) std::abort();
    }
}

void curve() {
    std::array<double, 32> costs{};
    for (std::size_t i = 0; i < costs.size(); ++i) {
        costs[i] = static_cast<double>(verify_us(i + 1)) / 1000.0;
    }
    std::cout << "\nalpha  K*  optimal_speedup  speedup_K4  speedup_K8\n";
    for (int step = 0; step <= 10; ++step) {
        const Model model{step / 10.0, draft_us / 1000.0, baseline_us / 1000.0};
        const auto best = model.optimal(costs).value();
        std::cout << model.alpha << std::setw(4) << best.depth << std::setw(17) << best.speedup
                  << std::setw(12) << model.evaluate(4, costs[3])->speedup
                  << std::setw(12) << model.evaluate(8, costs[7])->speedup << '\n';
    }
}

} // namespace

int main() {
    const auto rounds = workload();
    constexpr Config config{baseline_us, 256, 0.15};
    RoundProfiler p(config);
    profile(p, rounds);
    const auto reference = p.totals();
    std::array<double, 9> timings{};
    for (auto& ns : timings) {
        p = RoundProfiler(config);
        const auto start = std::chrono::steady_clock::now();
        profile(p, rounds);
        const auto stop = std::chrono::steady_clock::now();
        ns = std::chrono::duration<double, std::nano>(stop - start).count() /
             static_cast<double>(rounds.size());
        if (p.totals() != reference || p.totals().rounds != round_count) return EXIT_FAILURE;
    }
    std::sort(timings.begin(), timings.end());
    const auto& t = p.totals();
    std::cout << std::fixed << std::setprecision(3)
              << "rounds=" << t.rounds << " passes=" << timings.size()
              << " profiler_bytes=" << sizeof(p) << '\n'
              << "ingest_ns/round median=" << timings[timings.size() / 2]
              << " min=" << timings.front() << " max=" << timings.back() << '\n'
              << "committed=" << t.committed() << " mean=" << t.mean_committed()
              << " fitted_mean=" << p.analyze().geometric_mean_committed
              << " tok/s=" << t.tokens_per_second() << " speedup=" << p.speedup() << '\n'
              << "drift rises=" << p.drift().rises << " falls=" << p.drift().falls << "\n\n"
              << "domain     alpha   mean_committed  speedup\n";
    for (const auto& phase : p.phases()) {
        std::cout << std::left << std::setw(11) << phase.tag() << std::right << phase.totals.alpha()
                  << std::setw(17) << phase.totals.mean_committed()
                  << std::setw(9) << phase.totals.speedup(baseline_us) << '\n';
    }
    curve();
}
