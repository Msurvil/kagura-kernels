// SPDX-License-Identifier: MIT
#include "aps/simulator.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <iostream>
#include <random>
#include <string_view>

using namespace aps;

void timelines();
void correlated();
void validation();

namespace {

void predictors() {
    const Shape shape{3, 16, 2};
    MarkovTransitionPredictor markov(shape, 4);
    WindowMomentumPredictor momentum(shape);
    OracleLookaheadPredictor oracle(shape);
    const std::array current{0u, 1u}, other{2u, 3u}, next{9u, 4u}, alt{7u, 6u};
    std::array<Expert, 4> out{};
    CHECK(markov.table_entries() == 2 * 16 * 4);
    CHECK(momentum.table_entries() == 3 * 16);
    CHECK(markov.predict(0, current, out) == 0);
    CHECK(momentum.predict(0, current, out) == 0);
    CHECK(oracle.predict(0, current, out, next) == 2);
    CHECK(out[0] == 9 && out[1] == 4);
    CHECK(oracle.predict(2, current, out) == 0);
    CHECK(oracle.predict(0, current, std::span(out).first(1), alt) == 1 && out[0] == 7);

    // Run past the 16-bit sample limit. Different source rows keep different modes.
    for (int i = 0; i < 70'000; ++i) {
        markov.observe(0, current);
        markov.observe(1, next);
        markov.observe(0, other);
        markov.observe(1, alt);
    }
    CHECK(markov.predict(0, current, out) == 2 && out[0] == 4 && out[1] == 9);
    CHECK(markov.predict(0, other, out) == 2 && out[0] == 6 && out[1] == 7);
    CHECK(markov.predict(1, next, out) == 0);
    CHECK(markov.table_entries() == 128);
    markov.reset();
    CHECK(markov.predict(0, current, out) == 0);
    // One frequent source cannot drown out a rare source with a more certain target.
    for (int i = 0; i < 10; ++i) {
        markov.observe(0, current);
        markov.observe(1, i % 2 ? next : alt);
    }
    markov.observe(0, other);
    markov.observe(1, current);
    CHECK(markov.predict(0, std::array{0u, 2u}, out) == 4);
    CHECK(out == std::array{0u, 1u, 4u, 6u});

    momentum.observe(1, next);
    momentum.observe(1, alt);
    CHECK(momentum.predict(0, current, out) == 4);
    CHECK(out == std::array{6u, 7u, 4u, 9u});
    CHECK(momentum.predict(1, current, out) == 0);
    for (int i = 0; i < 200; ++i) momentum.observe(1, alt);
    CHECK(momentum.predict(0, current, out) == 2);
    momentum.reset();
    CHECK(momentum.predict(0, current, out) == 0);

    // Force churn in small rows and verify exact rankings after a reset and replay.
    const auto trace = make_trace(shape, 200);
    for (Predictor* strategy : std::array<Predictor*, 3>{&markov, &momentum, &oracle}) {
        std::vector<Expert> first;
        for (int pass = 0; pass < 2; ++pass) {
            strategy->reset();
            std::vector<Expert> ranking;
            for (std::size_t t = 0; t < trace.tokens(); ++t) {
                for (Layer l = 0; l < shape.num_layers; ++l) {
                    const auto route = trace.at(t, l);
                    strategy->observe(l, route);
                    const auto future = l == 2 ? Route{} : trace.at(t, l + 1);
                    const auto n = strategy->predict(l, route, out, future);
                    CHECK(n <= out.size() && (l != 2 || n == 0));
                    ranking.push_back(static_cast<Expert>(n));
                    for (std::size_t j = 0; j < n; ++j) ranking.push_back(out[j]);
                }
            }
            if (pass == 0) first = ranking;
            else CHECK(first == ranking);
        }
    }
}

void conserved(const PrefetchScheduler& sched) {
    const auto c = sched.counts();
    CHECK(c.free + c.ready + c.in_flight + c.pinned == sched.capacity());
}

void scheduler() {
    const Shape shape{3, 8, 3};
    ResidentSet cache(shape);
    cache.set({1, 0});
    cache.set({1, 0});
    CHECK(cache.count(1) == 1 && !cache.contains({0, 0}));
    PrefetchScheduler sched(shape, 3);
    const std::array route{0u, 1u, 2u};
    auto work = sched.begin_layer(0, route, cache);
    CHECK(work.demand.size() == 3 && work.pinned.empty());
    const auto first = sched.plan(std::array{0u, 1u, 1u, 3u}, cache);
    CHECK(first.size() == 2);
    const Ticket a = first[0], b = first[1];
    CHECK(a.key == Key{1, 1} && b.key == Key{1, 3});
    CHECK(sched.complete(b) && !sched.complete(b));
    const auto more = sched.plan(std::array{3u, 1u, 4u, 5u}, cache);
    CHECK(more.size() == 1 && more[0].key == Key{1, 4});
    const Ticket c = more[0];
    CHECK(sched.plan(route, cache).empty());
    CHECK(sched.counts().ready == 1 && sched.counts().in_flight == 2);
    sched.end_layer();
    work = sched.begin_layer(1, route, cache);
    CHECK(work.pinned.size() == 1 && work.pinned[0] == a);
    CHECK(work.cancelled.size() == 2 && work.cancelled[0] == b && work.cancelled[1] == c);
    CHECK(work.demand.size() == 1 && work.demand[0] == 2);
    CHECK(!sched.ready(b) && !sched.complete(c));
    expect_throw<std::logic_error>([&] { sched.end_layer(); });
    CHECK(sched.complete(a) && sched.ready(a));
    const auto second = sched.plan(route, cache);
    CHECK(second.size() == 3);
    for (const auto& ticket : second) {
        CHECK(ticket.slot / 3 != a.slot / 3);
        CHECK(sched.complete(ticket));
    }
    CHECK(sched.counts().pinned == 1 && sched.counts().ready == 3);
    conserved(sched);
    sched.end_layer();
    cache.set({2, 1}); // became resident after issue
    work = sched.begin_layer(2, route, cache);
    CHECK(work.cancelled.size() == 1 && work.pinned.size() == 2 && work.demand.empty());
    CHECK(sched.plan(route, cache).empty());
    sched.end_layer();
    CHECK(sched.counts().free == 6);

    // Same layer, expert and physical slot on a later token, different generation.
    for (int token = 0; token < 2; ++token) {
        sched.begin_layer(0, route, cache);
        const Ticket fresh = sched.plan(route, cache)[0];
        if (token == 1) CHECK(fresh.slot == a.slot && fresh.generation != a.generation);
        CHECK(!sched.complete(a) && !sched.ready(fresh));
        CHECK(sched.complete(fresh));
        for (const auto& ticket : sched.plan(std::array{5u}, cache)) CHECK(sched.complete(ticket));
        sched.end_layer();
        work = sched.begin_layer(1, route, cache);
        for (const auto& pin : work.pinned) {
            if (!sched.ready(pin)) CHECK(sched.complete(pin));
        }
        sched.end_layer();
        sched.begin_layer(2, route, cache);
        sched.end_layer();
        CHECK(sched.counts().free == 6);
    }
}

void stress() {
    constexpr Shape shape{5, 64, 8};
    constexpr std::size_t budget = 8;
    const auto trace = make_trace(shape, 20'000);
    PrefetchScheduler sched(shape, budget);
    ResidentSet cache(shape);
    std::mt19937_64 rng(12345);
    std::bitset<64> issued;
    for (std::size_t t = 0; t < trace.tokens(); ++t) {
        for (Layer l = 0; l < shape.num_layers; ++l) {
            const auto actual = trace.at(t, l);
            for (int i = 0; i < 4; ++i) cache.set({l, static_cast<Expert>(rng() % 64)}, rng() % 4 == 0);
            const auto work = sched.begin_layer(l, actual, cache);
            CHECK(work.pinned.size() + work.cancelled.size() == issued.count());
            std::bitset<64> pins, demand;
            for (Expert id : actual) {
                if (cache.contains({l, id})) continue;
                (issued[id] ? pins : demand).set(id);
            }
            for (const auto& ticket : work.cancelled) {
                CHECK(!pins[ticket.key.expert] && !sched.complete(ticket));
            }
            for (const auto& ticket : work.pinned) {
                CHECK(pins[ticket.key.expert]);
                pins.reset(ticket.key.expert);
                if (!sched.ready(ticket)) CHECK(sched.complete(ticket));
            }
            for (Expert id : work.demand) {
                CHECK(demand[id]);
                demand.reset(id);
            }
            CHECK(pins.none() && demand.none());
            CHECK(sched.counts().pinned == work.pinned.size());
            issued.reset();
            for (int batch = 0; batch < 3; ++batch) {
                std::array<Expert, 7> candidates{};
                for (auto& id : candidates) id = static_cast<Expert>(rng() % 64);
                candidates.back() = candidates.front();
                const auto tickets = sched.plan(candidates, cache);
                std::size_t n = 0;
                for (Expert id : candidates) {
                    if (l + 1 == shape.num_layers || issued.count() == budget) break;
                    if (issued[id] || cache.contains({l + 1, id})) continue;
                    CHECK(n < tickets.size() && tickets[n].key == Key{l + 1, id});
                    issued.set(id);
                    if (rng() % 2) CHECK(sched.complete(tickets[n]));
                    ++n;
                }
                CHECK(n == tickets.size());
                conserved(sched);
            }
            sched.end_layer();
            CHECK(sched.counts().free + issued.count() == sched.capacity());
            CHECK(sched.counts().pinned == 0);
        }
        CHECK(sched.counts().free == sched.capacity());
    }

    // Replay the same 20,000 steps end to end, including learned rankings
    // and a mix of ready, partial and queued transfers at the boundaries.
    MarkovTransitionPredictor markov(shape);
    SimulationConfig cfg;
    cfg.layer_compute_cycles = {1, 100'000, 300'000, 800'000, 0};
    const auto run = simulate(trace, cfg, &markov, &cache);
    CHECK(run.prefetch_hits && run.late_prefetches && run.cancellations);
    CHECK(run.prefetch_hits + run.late_prefetches + run.cancellations == run.prefetch_issued);
    CHECK(run.resident_hits + run.nonresident_requests == trace.routes.size());
    CHECK(run.demand_only_cycles == simulate(trace, cfg, nullptr, &cache).total_cycles);
    CHECK(run.total_cycles < run.demand_only_cycles);
}

} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view suite = argv[1];
        if (suite == "predictors") predictors();
        else if (suite == "scheduler") scheduler();
        else if (suite == "stress") stress();
        else if (suite == "timelines") timelines();
        else if (suite == "correlated") correlated();
        else if (suite == "validation") validation();
        else throw std::runtime_error("unknown test suite");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
