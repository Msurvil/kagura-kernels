// SPDX-License-Identifier: MIT
#include "aps/simulator.hpp"
#include "check.hpp"

#include <array>
#include <cmath>
#include <limits>

using namespace aps;

namespace {

class FixedRanking final : public Predictor {
public:
    FixedRanking(Shape shape, Route order) : Predictor(shape), order_(order) {}
    void reset() noexcept override {}
    void observe(Layer, Route) override {}
    std::size_t predict(Layer, Route, std::span<Expert> out, Route future) const override {
        CHECK(future.empty());
        std::size_t n = 0;
        for (auto id : order_) {
            if (n == out.size()) break;
            out[n++] = id;
        }
        return n;
    }
private:
    Route order_;
};

void accounting(const SimulationResult& r, const Trace& trace, const SimulationConfig& cfg) {
    CHECK(r.prefetch_hits + r.late_prefetches + r.cancellations == r.prefetch_issued);
    CHECK(r.resident_hits + r.nonresident_requests == trace.routes.size());
    CHECK(r.useful_prefetch_bytes + r.demand_bytes == r.nonresident_requests * cfg.bytes_per_expert);
    CHECK(r.useful_prefetch_bytes == (r.prefetch_hits + r.late_prefetches) * cfg.bytes_per_expert);
    CHECK(r.wasted_io_bytes <= r.cancellations * cfg.bytes_per_expert);
    CHECK(r.total_cycles <= r.demand_only_cycles && r.stall_cycles <= r.total_cycles);
    CHECK(r.prefetch_hit_rate >= 0 && r.prefetch_hit_rate <= 1);
    CHECK(r.useful_bytes_ratio >= 0 && r.useful_bytes_ratio <= 1);
}

} // namespace

void timelines() {
    const Trace trace{{2, 6, 2}, {0, 1, 2, 3}};
    OracleLookaheadPredictor oracle(trace.shape);
    // Five payload cycles, three latency cycles, two transfers per layer.
    SimulationConfig cfg{2, 10, 2000, 1000, 3, 0, {8, 2}};
    const auto base = simulate(trace, cfg);
    CHECK(base.total_cycles == 36 && base.stall_cycles == 26 && base.speedup == 1);
    CHECK(base.demand_bytes == 40 && base.prefetch_hit_rate == 0 && base.useful_bytes_ratio == 0);
    const auto perfect = simulate(trace, cfg, &oracle);
    CHECK(perfect.prefetch_hits == 1 && perfect.late_prefetches == 1);
    CHECK(perfect.total_cycles == 28 && perfect.stall_cycles == 18);
    CHECK(perfect.total_stall_ms == 18 && perfect.prefetch_hit_rate == 0.25);
    CHECK(perfect.useful_bytes_ratio == 1 && perfect.wasted_io_bytes == 0);
    CHECK(std::abs(perfect.effective_tok_s - 1000.0 / 28) < 1e-10);
    CHECK(std::abs(perfect.speedup - 36.0 / 28) < 1e-10);
    accounting(perfect, trace, cfg);

    ResidentSet cache(trace.shape);
    cache.set({1, 2});
    cfg.prefetch_budget_slots = 1;
    auto r = simulate(trace, cfg, &oracle, &cache);
    CHECK(r.resident_hits == 1 && r.prefetch_issued == 1 && r.prefetch_hits == 1);
    CHECK(r.stall_cycles == 13 && r.demand_only_cycles == 31);
    CHECK(r.demand_only_cycles == simulate(trace, cfg, nullptr, &cache).total_cycles);
    accounting(r, trace, cfg);

    // The first request is cancelled in the middle of its payload. The two
    // useful queued requests can start immediately, without a second latency.
    const std::array wrong_first{4u, 2u, 3u};
    FixedRanking front(trace.shape, wrong_first);
    cfg.prefetch_budget_slots = 3;
    cfg.layer_compute_cycles[0] = 6;
    r = simulate(trace, cfg, &front);
    CHECK(r.wasted_io_bytes == 6 && r.cancellations == 1);
    CHECK(r.prefetch_hits == 0 && r.late_prefetches == 2 && r.stall_cycles == 23);
    CHECK(r.useful_bytes_ratio == 20.0 / 26 && r.total_cycles == 31);
    accounting(r, trace, cfg);
    cfg.layer_compute_cycles[0] = 10;
    r = simulate(trace, cfg, &front);
    CHECK(r.wasted_io_bytes == 10 && r.stall_cycles == 21 && r.late_prefetches == 2);

    const std::array wrong_last{2u, 4u};
    FixedRanking back(trace.shape, wrong_last);
    cfg.prefetch_budget_slots = 2;
    r = simulate(trace, cfg, &back);
    CHECK(r.wasted_io_bytes == 4 && r.prefetch_hits == 1 && r.demand_bytes == 30);
    CHECK(r.stall_cycles == 21 && r.useful_bytes_ratio == 10.0 / 14);
    cfg.layer_compute_cycles[0] = 6;
    r = simulate(trace, cfg, &back);
    // Two remaining payload cycles overlap the demand's three latency cycles.
    CHECK(r.wasted_io_bytes == 0 && r.stall_cycles == 21 && r.late_prefetches == 1);
    cfg.layer_compute_cycles[0] = 0;
    r = simulate(trace, cfg, &back);
    CHECK(r.stall_cycles == 26 && r.speedup == 1 && r.wasted_io_bytes == 0);
    cfg.bandwidth_bytes_per_second = 3000; // ceil(10/3) == 4 cycles per payload
    cfg.layer_compute_cycles[0] = 7;
    r = simulate(trace, cfg, &oracle);
    CHECK(r.prefetch_hits == 1 && r.stall_cycles == 15 && r.demand_only_cycles == 31);
    cfg.prefetch_budget_slots = 0;
    r = simulate(trace, cfg, &oracle);
    CHECK(r.total_cycles == r.demand_only_cycles && !r.prefetch_issued);

    // Every route is resident. No payload or latency should be billed.
    for (Layer l = 0; l < 2; ++l) {
        for (Expert e : trace.at(0, l)) cache.set({l, e});
    }
    cfg.prefetch_budget_slots = 2;
    r = simulate(trace, cfg, &oracle, &cache);
    CHECK(r.total_cycles == 9 && r.stall_cycles == 0 && r.resident_hits == 4);
    CHECK(r.prefetch_hit_rate == 0 && r.speedup == 1 && !r.prefetch_issued);
}

void correlated() {
    const Shape shape{12, 64, 8};
    const auto trace = make_trace(shape, 512);
    CHECK(trace.routes == make_trace(shape, 512).routes);
    CHECK(trace.routes != make_trace(shape, 512, {99, 1.1, 65, 15}).routes);
    OracleLookaheadPredictor oracle(shape);
    MarkovTransitionPredictor markov(shape);
    WindowMomentumPredictor momentum(shape);
    ResidentSet cache(shape);
    for (Layer l = 0; l < shape.num_layers; ++l) cache.set({l, l});
    for (std::size_t budget : {3u, 8u}) {
        SimulationConfig cfg;
        cfg.prefetch_budget_slots = budget;
        for (Cycle compute : {120'000u, 800'000u}) {
            cfg.compute_cycles = compute;
            const auto demand = simulate(trace, cfg, nullptr, &cache);
            const auto best = simulate(trace, cfg, &oracle, &cache);
            CHECK(best.wasted_io_bytes == 0 && best.useful_bytes_ratio == 1);
            accounting(best, trace, cfg);
            for (Predictor* p : std::array<Predictor*, 2>{&markov, &momentum}) {
                const auto real = simulate(trace, cfg, p, &cache);
                CHECK(real.demand_only_cycles == demand.total_cycles);
                CHECK(best.effective_tok_s >= real.effective_tok_s);
                CHECK(real.effective_tok_s > demand.effective_tok_s);
                CHECK(best.prefetch_hits >= real.prefetch_hits && real.prefetch_hits > 0);
                CHECK(real.wasted_io_bytes > 0 && real.speedup > 1);
                CHECK(real.total_cycles == simulate(trace, cfg, p, &cache).total_cycles);
                accounting(real, trace, cfg);
            }
        }
    }
    const auto single = make_trace({1, 8, 8}, 16, {12, 5000, 100, 0});
    OracleLookaheadPredictor one(single.shape);
    const auto result = simulate(single, {}, &one);
    CHECK(result.total_cycles == result.demand_only_cycles && !result.prefetch_issued);
}

void validation() {
    using Invalid = std::invalid_argument;
    using Bounds = std::out_of_range;
    using Order = std::logic_error;
    const Shape shape{2, 6, 2};
    const std::array valid{0u, 1u};
    expect_throw<Invalid>([] { Shape{0, 1, 1}.validate(); });
    expect_throw<Invalid>([] { Shape{2, 1, 2}.validate(); });
    expect_throw<Invalid>([] { Trace{{2, 8, 0}, {0}}.tokens(); });
    expect_throw<Invalid>([&] { make_trace(shape, 0); });
    expect_throw<Invalid>([&] { make_trace(shape, 1, {1, 1, 90, 30}); });
    expect_throw<Invalid>([&] { MarkovTransitionPredictor bad(shape, 0); });
    expect_throw<Invalid>([&] { PrefetchScheduler bad(shape, 7); });
    expect_throw<Invalid>([&] { Trace{shape, {1, 2}}.tokens(); });
    expect_throw<std::overflow_error>([&] { make_trace(shape, std::numeric_limits<std::size_t>::max()); });
    PrefetchScheduler sched(shape, 2);
    ResidentSet cache(shape);
    expect_throw<Order>([&] { sched.plan(valid, cache); });
    expect_throw<Order>([&] { sched.end_layer(); });
    expect_throw<Order>([&] { sched.begin_layer(1, valid, cache); });
    expect_throw<Invalid>([&] { sched.begin_layer(0, std::array{2u, 2u}, cache); });
    expect_throw<Bounds>([&] { sched.begin_layer(0, std::array{2u, 6u}, cache); });
    expect_throw<Invalid>([&] { sched.begin_layer(0, valid, ResidentSet({2, 7, 2})); });
    sched.begin_layer(0, valid, cache);
    expect_throw<Bounds>([&] { sched.plan(std::array{1u, 8u}, cache); });
    CHECK(sched.counts().free == 4 && !sched.complete({{1, 0}, 10, 1}));
    expect_throw<Order>([&] { sched.begin_layer(0, valid, cache); });
    expect_throw<Bounds>([&] { cache.set({2, 0}); });

    const auto trace = make_trace(shape, 1);
    expect_throw<Bounds>([&] { trace.at(1, 0); });
    SimulationConfig cfg;
    cfg.layer_compute_cycles = {1};
    expect_throw<Invalid>([&] { simulate(trace, cfg); });
    cfg.layer_compute_cycles.clear();
    cfg.clock_hz = 0;
    expect_throw<Invalid>([&] { simulate(trace, cfg); });
    cfg.clock_hz = std::numeric_limits<Cycle>::max();
    expect_throw<std::overflow_error>([&] { simulate(trace, cfg); });
    cfg.clock_hz = 1;
    cfg.compute_cycles = std::numeric_limits<Cycle>::max();
    expect_throw<std::overflow_error>([&] { simulate(trace, cfg); });
    OracleLookaheadPredictor oracle(shape);
    std::array<Expert, 2> out{};
    expect_throw<Invalid>([&] { oracle.predict(0, valid, out); });
}
