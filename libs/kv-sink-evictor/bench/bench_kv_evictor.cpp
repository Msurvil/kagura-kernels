// SPDX-License-Identifier: MIT
#include <kv_sink_evictor/evictor.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace kv_sink_evictor;
using Clock = std::chrono::steady_clock;

void require(bool ok) {
    if (!ok) {
        std::fputs("benchmark validation failed\n", stderr);
        std::exit(1);
    }
}

void measure(std::size_t budget) {
    const auto window = budget / 4;
    constexpr std::size_t sinks = 4;
    Evictor e({sinks, budget - window - sinks, window, 0.99});
    std::vector<Position> kept(budget);
    std::vector<std::size_t> evicted(1);
    std::vector<float> weights(budget + 1);

    // Combine a diffuse background with prefix sinks, Zipf spikes every
    // 64 tokens and a harmonic tail in the last quarter-budget.
    std::vector<double> base(3 * budget);
    std::vector<double> prefix(base.size() + 1);
    for (std::size_t i = 0; i < base.size(); ++i) {
        base[i] = 1.0 / static_cast<double>(budget);
        if (i < sinks) {
            base[i] += 0.25;
        } else if (i % 64 == 31) {
            base[i] += 1.0 / static_cast<double>(1 + i / 64);
        }
        prefix[i + 1] = prefix[i] + base[i];
    }
    std::vector<double> recent(window + 1);
    double tail_mass = 0;
    for (std::size_t age = 1; age <= window; ++age) {
        recent[age] = 1.0 / static_cast<double>(age);
        tail_mass += recent[age];
    }

    require(e.ingest_attention_scores(std::span(weights).first(budget)) == Status::ok);
    require(e.plan_eviction(budget, evicted, kept).kept_count == budget);
    Clock::duration total{};
    double retained = 0;
    double sliding = 0;
    for (std::size_t t = budget; t < 3 * budget; ++t) {
        // Score the *previous* cache against this query, before either policy
        // can see it. Both caches include the entire recent tail.
        const double normalizer = prefix[t] + tail_mass;
        double resident_mass = 0;
        for (std::size_t i = 0; i < budget; ++i) {
            const auto pos = static_cast<std::size_t>(kept[i]);
            const auto age = t - pos;
            const double mass = base[pos] + (age <= window ? recent[age] : 0.0);
            resident_mass += mass;
            weights[i] = static_cast<float>(mass / normalizer);
        }
        weights[budget] = 0; // The new row has not received attention yet.
        const auto start = Clock::now();
        const auto status = e.ingest_attention_scores(weights);
        const auto plan = e.plan_eviction(budget, evicted, kept);
        const auto stop = Clock::now();
        require(status == Status::ok && plan.status == Status::ok && plan.evicted_count == 1 &&
                plan.kept_count == budget && kept.back() == t);
        if (t >= 2 * budget) {
            total += stop - start;
            retained += resident_mass / normalizer;
            sliding += (prefix[t] - prefix[t - budget] + tail_mass) / normalizer;
        }
    }
    require(e.verify_invariants());
    const auto steps = static_cast<double>(budget);
    const auto us = std::chrono::duration<double, std::micro>(total).count() / steps;
    std::printf("%6zu  %10.3f  %10.2f%%  %10.2f%%\n", budget, us, retained * 100 / steps,
                sliding * 100 / steps);
}

} // namespace

int main() {
    std::puts("budget     us/step    sink+H2O      sliding");
    for (std::size_t budget : {1024u, 4096u, 16384u}) {
        measure(budget);
    }
}
