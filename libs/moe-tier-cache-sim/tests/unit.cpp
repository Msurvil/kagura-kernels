// SPDX-License-Identifier: MIT
#include "moe_cache/simulation.hpp"
#include "test.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
using namespace moe_cache;
using Index = std::size_t;

bool near(double a, double b) { return std::abs(a - b) < 1e-10; }

void boundaries() {
    for (auto policy : policies) {
        LayerCache empty(0, {}, policy);
        CHECK(empty.access({}) == Batch{});
        CHECK(empty.valid());
        raises<std::out_of_range>([&] { empty.locate(0); });
        LayerCache bypass(4, {}, policy);
        const Route all{2, 0, 1, 2, 3, 0};
        for (int i = 0; i < 2; ++i) {
            CHECK(bypass.access(all) == Batch{0, 0, 4});
            CHECK(bypass.valid() && bypass.used() == Budget{});
        }
        constexpr std::array<Count, 4> freq{1, 2, 10, 1};
        for (Budget budget : {Budget{4, 0}, Budget{0, 4}, Budget{2, 2}}) {
            LayerCache full(4, budget, policy, freq);
            CHECK(full.access(all) == Batch{0, 0, 4});
            CHECK(full.used() == budget);
            CHECK(full.access(all) == Batch{budget.vram, budget.ram, 0});
            CHECK(full.valid());
            const auto loc = full.locate(2);
            raises<std::out_of_range>([&] { full.access(Route{2, 1, 4}); });
            CHECK(full.valid() && full.locate(2) == loc);
            CHECK(full.access({}) == Batch{});
        }
        // Protect both late hits before servicing the leading cold miss.
        LayerCache pinned(5, {1, 1}, policy);
        CHECK(pinned.access(Route{0, 1, 2}) == Batch{0, 0, 3});
        const auto zero = pinned.locate(0);
        const auto one = pinned.locate(1);
        CHECK(zero.tier == Tier::vram && one.tier == Tier::ram);
        CHECK(pinned.access(Route{3, 4, 1, 0, 4}) == Batch{1, 1, 2});
        CHECK(pinned.locate(0) == zero && pinned.locate(1) == one);
        CHECK(pinned.valid());
        CHECK(pinned.access(Route{1}) == Batch{0, 1, 0});
        CHECK(pinned.locate(1) == zero && pinned.locate(0) == one);
        CHECK(pinned.valid());
    }
    raises<std::invalid_argument>([] { LayerCache c(4, {3, 2}, Policy::lru); });
    raises<std::invalid_argument>([] {
        LayerCache c(2, {}, Policy::pinned_hot_arc, std::array<Count, 1>{1});
    });
}

void policy_sequences() {
    auto feed = [](LayerCache& cache, const Route& stream) {
        for (const auto id : stream) {
            cache.access(std::span(&id, 1));
            CHECK(cache.valid());
        }
    };
    LayerCache lru(6, {2, 2}, Policy::lru);
    feed(lru, {0, 1, 0, 2, 3, 4});
    CHECK(lru.locate(1).tier == Tier::nvme);
    CHECK(lru.locate(0).tier == Tier::ram && lru.locate(2).tier == Tier::ram);
    CHECK(lru.access(Route{5, 0, 4, 2}) == Batch{1, 2, 1});
    CHECK(lru.locate(4).tier == Tier::vram && lru.locate(5).tier == Tier::vram);

    LayerCache lfu(6, {2, 0}, Policy::lfu_aging);
    feed(lfu, {0, 0, 0, 1, 2, 3});
    CHECK(lfu.locate(0).tier == Tier::vram);
    feed(lfu, {4});
    CHECK(lfu.locate(0).tier == Tier::nvme);
    feed(lfu, Route(200, 4));
    for (int i = 0; i < 200; ++i) feed(lfu, {0, 1, 2});
    CHECK(lfu.locate(4).tier == Tier::nvme);

    LayerCache arc(4, {2, 0}, Policy::arc);
    feed(arc, {0, 1, 0, 2});
    CHECK(arc.locate(1).tier == Tier::nvme);
    feed(arc, {1}); // B1 hit grows recent target and displaces frequent 0.
    CHECK(arc.locate(0).tier == Tier::nvme && arc.locate(2).tier == Tier::vram);
    feed(arc, {0}); // B2 hit shrinks recent target.
    CHECK(arc.locate(2).tier == Tier::nvme && arc.locate(1).tier == Tier::vram);

    LayerCache tiny(8, {3, 0}, Policy::w_tinylfu);
    feed(tiny, {0, 1, 2, 3});
    CHECK(tiny.locate(2).tier == Tier::nvme); // one-off candidate loses tie
    feed(tiny, {3, 3, 4});
    CHECK(tiny.locate(3).tier == Tier::vram && tiny.locate(0).tier == Tier::nvme);
    feed(tiny, {1, 4, 4, 4, 5});
    CHECK(tiny.locate(1).tier == Tier::vram); // protected segment

    LayerCache fixed(6, {2, 1}, Policy::pinned_hot_arc, std::array<Count, 6>{1, 4, 6, 10, 1, 0});
    feed(fixed, {0, 1, 2});
    CHECK(fixed.used().vram == 1); // reserved slot is still cold
    feed(fixed, {3});
    const auto hot = fixed.locate(3);
    feed(fixed, {4, 2, 5, 1, 0, 2});
    CHECK(hot.tier == Tier::vram && fixed.locate(3) == hot);
}

Count objective(Histogram rows, const Allocation& slots) {
    Count result = 0;
    for (Index l = 0; l < rows.size(); ++l) {
        std::sort(rows[l].begin(), rows[l].end(), std::greater<>());
        for (Index j = 0; j < slots[l].vram + slots[l].ram; ++j) {
            result += rows[l][j] * (j < slots[l].vram ? 5U : 3U);
        }
    }
    return result;
}

void budgets() {
    const Histogram freq{{4, 6, 1}, {2, 8, 2}};
    for (Index h = 0; h <= 6; ++h) {
        for (Index w = 0; h + w <= 6; ++w) {
            const auto tuned = optimize(freq, {h, w});
            const auto equal = uniform(2, 3, {h, w});
            for (const auto& slots : {tuned, equal}) {
                CHECK(slots[0].vram + slots[1].vram == h);
                CHECK(slots[0].ram + slots[1].ram == w);
                for (auto layer : slots) CHECK(layer.vram + layer.ram <= 3);
            }
            Count best = 0;
            for (Index i = 0; i <= h; ++i) {
                for (Index j = 0; j <= w; ++j) {
                    if (i + j <= 3 && h + w - i - j <= 3) {
                        best = std::max(best, objective(freq, {{i, j}, {h - i, w - j}}));
                    }
                }
            }
            CHECK(objective(freq, tuned) == best);
        }
    }
    CHECK(optimize({{0, 0, 0}, {0, 0, 0}}, {3, 2}) == uniform(2, 3, {3, 2}));
    CHECK(optimize({{50, 49, 1}, {25, 24, 23}}, {2, 2}) == Allocation{{2, 0}, {0, 2}});
    CHECK(uniform(40, 256, {1800, 7800}) == Allocation(40, {45, 195}));
    raises<std::invalid_argument>([] { optimize({{2}, {3, 4}}, {}); });
    raises<std::invalid_argument>([] { uniform(2, 3, {4, 3}); });
    raises<std::invalid_argument>([] { uniform(0, 3, {}); });
    raises<std::length_error>([] { uniform(no_slot, 2, {}); });
}

void traces() {
    for (auto workload : workloads) {
        const auto t = generate(workload, {4, 32, 8, 2}, 130, 444);
        CHECK(t.routes == generate(workload, {4, 32, 8, 2}, 130, 444).routes);
        CHECK(t.routes != generate(workload, {4, 32, 8, 2}, 130, 445).routes);
        CHECK(t.rounds() == 130);
        for (Index r = 0; r < t.rounds(); ++r) {
            for (Index l = 0; l < t.layers; ++l) {
                const auto& ids = t.at(r, l);
                const auto length = workload == Workload::prefill_decode ? (r % 64 < 12 ? 40U : 8U) : 16U;
                CHECK(ids.size() == length);
                for (Index begin = 0; begin < ids.size(); begin += 8) {
                    std::array<bool, 32> seen{};
                    for (Index j = begin; j < begin + 8; ++j) {
                        CHECK(ids[j] < 32 && !seen[ids[j]]);
                        seen[ids[j]] = true;
                    }
                }
            }
        }
        const auto freq = histogram(t, 64);
        const auto slots = optimize(freq, {13, 90});
        Markov predictor(t, 64);
        for (const auto policy : policies) {
            const auto a = simulate(t, 64, slots, policy, freq, {}, &predictor);
            const auto b = simulate(t, 64, slots, policy, freq, {}, &predictor);
            const auto off = simulate(t, 64, slots, policy, freq, {});
            CHECK(a.ms_per_round() == b.ms_per_round() && a.issued == b.issued && a.useful == b.useful);
            CHECK(a.vram == off.vram && a.ram == off.ram && a.nvme == off.nvme);
            CHECK(a.useful <= a.issued && a.extra_disk <= a.issued - a.useful);
            CHECK(a.hidden_ms <= a.compute_ms && a.hidden_ms <= a.transfer_ms);
            CHECK(a.h2d() == off.h2d() + a.issued - a.useful);
        }
    }
    for (Index m = 1; m <= 5; ++m) {
        const auto t = generate(Workload::zipf, {1, 6, 6, m}, 2, 5);
        CHECK(t.at(0, 0).size() == 6 * m);
        CHECK(histogram(t, 2) == Histogram(1, std::vector<Count>(6, 2)));
    }
    raises<std::invalid_argument>([] { generate(Workload::shift, {1, 2, 3, 1}, 3, 1); });
    raises<std::invalid_argument>([] { (void)Trace{2, 3, {{1}}}.rounds(); });
    raises<std::out_of_range>([] { histogram({1, 2, {{2}}}, 1); });
}

void timing() {
    // One MB, 1 ms VRAM, 0.5 ms H2D and 1 ms NVMe per distinct expert.
    Hardware hw{1e6 / 1048576, 1, 1, 2, 1, 0.75};
    Trace t{2, 4, {}};
    for (int r = 0; r < 6; ++r) {
        t.routes.push_back({0, 0});
        t.routes.push_back({2, 1, 2});
    }
    t.routes.push_back({0});
    t.routes.push_back({1, 1});
    const auto freq = histogram(t, 6);
    CHECK(freq == Histogram{{6, 0, 0, 0}, {0, 6, 6, 0}});
    Markov predictor(t, 6);
    std::array<Expert, 3> out{};
    LayerCache next(4, {1, 0}, Policy::lru);
    CHECK(predictor.predict(0, Route{0, 0}, next, out) == 2 && out[0] == 1 && out[1] == 2);
    next.access(Route{1});
    CHECK(predictor.predict(0, Route{0}, next, out) == 1 && out[0] == 2);
    CHECK(predictor.predict(1, Route{0}, next, out) == 0);
    CHECK(predictor.predict(0, Route{3}, next, out) == 0);
    raises<std::out_of_range>([&] { predictor.predict(0, Route{0, 4}, next, out); });
    const Allocation slots(2, {0, 1});
    const auto off = simulate(t, 6, slots, Policy::lru, freq, hw);
    CHECK(off.nvme == 2 && off.requests() == 2 && near(off.ms_per_round(), 5.0));
    CHECK(near(off.h2d_gib_per_round(hw), 2e6 / 1073741824));
    const auto good = simulate(t, 6, slots, Policy::lru, freq, hw, &predictor, 1);
    CHECK(good.issued == 1 && good.useful == 1 && good.extra_disk == 0);
    CHECK(near(good.ms_per_round(), 4.25));
    const auto mixed = simulate(t, 6, slots, Policy::lru, freq, hw, &predictor, 2);
    CHECK(mixed.issued == 2 && mixed.useful == 1 && mixed.extra_disk == 1);
    CHECK(mixed.h2d() == 3 && near(mixed.ms_per_round(), 5.75));
    hw.overlap = 0;
    CHECK(near(simulate(t, 6, slots, Policy::lru, freq, hw, &predictor, 1).ms_per_round(), 5));
    hw.overlap = 1;
    t.routes.push_back({0});
    t.routes.push_back({1});
    const auto warm = simulate(t, 6, slots, Policy::lru, freq, hw, &predictor, 1);
    CHECK(warm.nvme == 2 && warm.ram == 2 && warm.useful == 2);
    CHECK(near(warm.hidden_ms, 1.5) && near(warm.ms_per_round(), 3.25));
    CHECK(near(simulate(t, 8, slots, Policy::arc, freq, hw).ms_per_round(), 0));
    hw.tflops = 0.0001;
    CHECK(near(hw.compute_ms(1, 2), 20));
    hw.overlap = 1.01;
    raises<std::invalid_argument>([&] { hw.validate(); });
    hw.overlap = 1;
    hw.h2d_gbs = std::numeric_limits<double>::quiet_NaN();
    raises<std::invalid_argument>([&] { hw.validate(); });
    hw.h2d_gbs = 0;
    raises<std::invalid_argument>([&] { hw.validate(); });
}
} // namespace

int main() {
    boundaries();
    policy_sequences();
    budgets();
    traces();
    timing();
    std::cout << "cache, allocator, trace, predictor and timing checks passed\n";
}
