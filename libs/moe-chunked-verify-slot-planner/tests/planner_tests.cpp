#include "moe/chunked_slot_planner.hpp"
#include "moe/reclaim.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace moe;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed: " #condition); } while (false)

Batch consecutive(std::size_t tokens, std::size_t k, ExpertId start = 0) {
    Batch batch{tokens, k};
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t r = 0; r < k; ++r) {
            batch.expert_ids[t][r] = start++;
        }
    }
    return batch;
}

std::uint64_t route_mask(const Batch& batch, ExpertId id) {
    std::uint64_t mask = 0;
    for (std::size_t t = 0; t < batch.tokens; ++t) {
        for (std::size_t k = 0; k < batch.top_k; ++k) {
            if (batch.expert_ids[t][k] == id) {
                mask |= std::uint64_t{1} << (t * batch.top_k + k);
            }
        }
    }
    return mask;
}

// A separate physical slot array models the transfers. A slow queue models
// LRU touches one at a time, independently of the planner's packing logic.
Plan run_checked(const Batch& batch, Placement placement, DynamicCache& cache) {
    const auto initial = cache.entries();
    const auto slots = initial.size();
    std::vector<Resident> lru(initial.begin(), initial.end());
    std::vector<ExpertId> contents(slots);
    for (const auto& r : initial) {
        contents.at(r.slot) = r.expert;
    }

    Plan plan;
    CHECK(plan_layer(batch, placement, cache, plan) == Status::ok);
    for (std::size_t i = 0; i < slots; ++i) {
        CHECK(initial[i].expert == lru[i].expert && initial[i].slot == lru[i].slot);
    }
    CHECK(plan.wave_count() > 0 && plan.wave_count() <= max_routes);
    CHECK(plan.wave(plan.wave_count()).empty());
    std::uint64_t done = 0;
    std::size_t hits = 0;
    std::size_t misses = 0;
    std::vector<bool> used(slots);
    for (std::size_t w = 0; w < plan.wave_count(); ++w) {
        const auto work = plan.wave(w);
        CHECK(!work.empty());
        std::fill(used.begin(), used.end(), false);
        for (const auto& a : work) {
            if (a.kind == Kind::hit || a.kind == Kind::load) {
                CHECK(a.slot < slots && !used[a.slot]);
                used[a.slot] = true;
            }
            if (a.kind == Kind::load) {
                contents[a.slot] = a.expert;
            }
        }

        for (const auto& a : work) {
            CHECK(a.token_k_mask != 0 && (done & a.token_k_mask) == 0);
            CHECK(a.token_k_mask == route_mask(batch, a.expert));
            done |= a.token_k_mask;
            const auto id = a.expert;
            if (!placement.cpu_offload.empty() && placement.cpu_offload[id]) {
                CHECK(w == 0 && a.kind == Kind::cpu && a.slot == no_slot);
            } else if (!placement.hi_core.empty() && placement.hi_core[id] != no_slot) {
                CHECK(w == 0 && a.kind == Kind::core && a.slot == placement.hi_core[id]);
            } else {
                const auto resident = std::find_if(initial.begin(), initial.end(),
                    [&](Resident r) { return r.expert == id; });
                if (resident != initial.end()) {
                    CHECK(w == 0 && a.kind == Kind::hit && a.slot == resident->slot);
                    ++hits;
                } else {
                    CHECK(a.kind == Kind::load && a.slot == lru.front().slot);
                    ++misses;
                }
                CHECK(contents.at(a.slot) == id);
                const auto it = std::find_if(lru.begin(), lru.end(),
                    [&](Resident r) { return r.slot == a.slot; });
                CHECK(it != lru.end());
                lru.erase(it);
                lru.push_back({a.slot, id});
            }
        }
    }
    CHECK(std::popcount(done) == static_cast<int>(batch.tokens * batch.top_k));
    CHECK(plan.hit_count() == hits && plan.miss_count() == misses);
    const auto dynamic = hits + misses;
    CHECK(plan.wave_count() == (dynamic == 0 ? 1 : (dynamic + slots - 1) / slots));
    if (slots != 0) {
        CHECK(plan.wave_count() - 1 <= (misses + slots - 1) / slots);
    }

    cache.commit(plan);
    for (std::size_t i = 0; i < slots; ++i) {
        const auto& r = cache.entries()[i];
        CHECK(lru[i].slot == r.slot && lru[i].expert == r.expert);
        CHECK(contents.at(r.slot) == r.expert);
    }
    return plan;
}

void all_cold() {
    std::array<Resident, 16> storage;
    DynamicCache cache(storage);
    const auto p = run_checked(consecutive(8, 8), {}, cache);
    CHECK(p.wave_count() == 4 && p.miss_count() == 64);
    for (std::size_t w = 0; w < 4; ++w) {
        CHECK(p.wave(w).size() == 16);
        for (std::size_t s = 0; s < 16; ++s) {
            const auto& a = p.wave(w)[s];
            CHECK(a.slot == s && a.expert == 16 * w + s);
            CHECK(a.token_k_mask == (std::uint64_t{1} << (16 * w + s)));
        }
    }
}

void mixed_placement() {
    std::array<Resident, 3> storage;
    DynamicCache cache(storage);
    CHECK(cache.seed(2, 5));
    CHECK(cache.seed(1, 9));
    CHECK(cache.seed(0, 8));
    std::array<Slot, 6> core{no_slot, 0, 1, no_slot, no_slot, no_slot};
    std::array<std::uint8_t, 6> cpu{0, 0, 1, 1, 0, 0};
    const auto p = run_checked(consecutive(2, 3), {core, cpu}, cache);
    CHECK(p.wave_count() == 1 && p.miss_count() == 2 && p.hit_count() == 1);
    CHECK(p.wave(0)[3].slot == 2);
    CHECK(p.wave(0)[4].slot == 1);
    CHECK(p.wave(0)[5].slot == 0);
}

void duplicates() {
    std::array<Resident, 1> storage;
    DynamicCache cache(storage);
    Batch batch{3, 3};
    batch.expert_ids[0] = {2, 3, 4};
    batch.expert_ids[1] = {4, 2, 3};
    batch.expert_ids[2] = {3, 4, 2};
    const auto p = run_checked(batch, {}, cache);
    CHECK(p.wave_count() == 3 && p.miss_count() == 3);
    CHECK(p.wave(0)[0].token_k_mask == 0x111);
    const auto repeat = run_checked(Batch{8, 8}, {}, cache);
    CHECK(repeat.miss_count() == 1 && repeat.wave(0)[0].token_k_mask == UINT64_MAX);
}

void pinned_boundary() {
    for (std::size_t n : {4u, 5u, 6u}) {
        std::array<Resident, 4> storage;
        DynamicCache cache(storage);
        CHECK(cache.seed(3, 2));
        CHECK(cache.seed(1, 3));
        const auto p = run_checked(consecutive(1, n), {}, cache);
        CHECK(p.hit_count() == 2 && p.miss_count() == n - 2);
        CHECK(p.wave_count() == (n == 4 ? 1u : 2u));
        CHECK(p.wave(0).size() == 4);
        CHECK(p.wave(0)[2].slot == 0 && p.wave(0)[3].slot == 2);
    }
}

void all_pinned() {
    std::array<Resident, 16> storage;
    DynamicCache cache(storage);
    for (ExpertId id = 1; id <= 16; ++id) {
        CHECK(cache.seed(16 - id, id));
    }
    const auto p = run_checked(consecutive(3, 6), {}, cache);
    CHECK(p.wave_count() == 2 && p.hit_count() == 16 && p.miss_count() == 2);
    CHECK(p.wave(0).size() == 16 && p.wave(1)[0].expert == 0);
    DynamicCache one(std::span{storage}.first(1));
    CHECK(one.seed(0, 63));
    const auto worst = run_checked(consecutive(8, 8), {}, one);
    CHECK(worst.wave_count() == 64 && worst.wave(0)[0].expert == 63);
}

void no_dynamic_slots() {
    DynamicCache cache({});
    const std::array<Slot, 2> core{42, no_slot};
    const std::array<std::uint8_t, 2> cpu{0, 1};
    auto p = run_checked(consecutive(1, 2), {core, cpu}, cache);
    CHECK(p.wave_count() == 1 && p.hit_count() == 0 && p.miss_count() == 0);
    CHECK(plan_layer(consecutive(1, 2), {core}, cache, p) == Status::no_dynamic_slots);
    CHECK(p.wave_count() == 0 && p.wave(0).empty());
}

void lru_replay() {
    std::array<Resident, 3> storage;
    DynamicCache cache(storage);
    run_checked(consecutive(1, 3), {}, cache);
    const auto hit = run_checked(consecutive(1, 1), {}, cache);
    CHECK(hit.hit_count() == 1 && hit.miss_count() == 0);
    const auto load = run_checked(consecutive(1, 1, 5), {}, cache);
    CHECK(load.wave(0)[0].slot == 1);
    const auto multi = run_checked(consecutive(1, 8), {}, cache);
    CHECK(multi.hit_count() == 3 && multi.wave_count() == 3);
    CHECK(cache.entries()[0].expert == 4 && cache.entries()[2].expert == 7);
    const auto repeat = run_checked(consecutive(1, 8), {}, cache);
    CHECK(repeat.hit_count() == 3 && repeat.miss_count() == 5);
}

void large_cache() {
    std::array<Resident, 96> storage;
    DynamicCache cache(storage);
    CHECK(cache.seed(92, 63));
    const auto p = run_checked(consecutive(8, 8), {}, cache);
    CHECK(p.hit_count() == 1 && p.wave_count() == 1);
    const auto again = run_checked(consecutive(8, 8), {}, cache);
    CHECK(again.hit_count() == 64 && again.miss_count() == 0);
}

void sparse_ids() {
    std::array<Resident, 16> storage;
    DynamicCache cache(storage);
    Batch batch{8, 8};
    // Choose many IDs with the same initial hash bucket.
    ExpertId id = 0;
    for (auto& row : batch.expert_ids) {
        for (auto& x : row) {
            while ((id * 2654435769u) >> 25 != 0) {
                ++id;
            }
            x = id++;
        }
    }
    batch.expert_ids[7][7] = empty_expert - 1;
    CHECK(cache.seed(15, empty_expert - 1));
    CHECK(run_checked(batch, {}, cache).miss_count() == 63);
}

void invalid_inputs() {
    std::array<Resident, 2> storage;
    DynamicCache cache(storage);
    CHECK(!cache.seed(2, 1) && !cache.seed(1, empty_expert));
    CHECK(cache.seed(0, 0) && !cache.seed(0, 1) && !cache.seed(1, 0));
    auto p = run_checked(consecutive(1, 2), {}, cache);
    for (const auto& bad : {Batch{0, 1}, Batch{9, 1}, Batch{1, 0}, Batch{1, 9}}) {
        CHECK(plan_layer(bad, {}, cache, p) == Status::invalid_shape);
        CHECK(p.wave(0).empty() && p.miss_count() == 0 && p.hit_count() == 0);
    }
    const std::array<Slot, 1> core{0};
    const std::array<std::uint8_t, 1> cpu{1};
    CHECK(plan_layer(consecutive(1, 2), {core}, cache, p) == Status::invalid_expert);
    CHECK(plan_layer(consecutive(1, 2), {{}, cpu}, cache, p) == Status::invalid_expert);
    CHECK(plan_layer(consecutive(1, 1, empty_expert), {}, cache, p) == Status::invalid_expert);
    CHECK(p.wave_count() == 0 && cache.entries()[0].expert == 0);
}

void reclaim_sweep() {
    const std::array<Slot, 6> core{0, no_slot, no_slot, no_slot, no_slot, no_slot};
    const std::array<std::uint8_t, 6> cpu{0, 1, 0, 0, 0, 0};
    const std::array layers{Placement{}, Placement{core, cpu}};
    const std::array trace{
        consecutive(1, 3),    consecutive(1, 3),
        consecutive(1, 2, 1), consecutive(1, 6),
        consecutive(1, 1, 1), consecutive(1, 2, 4)};
    const std::array<std::size_t, 3> sweep{4, 2, 1};
    constexpr auto mib = 1024u * 1024u;
    const auto analysis = analyze_trace(trace, layers, sweep, {4, 3 * mib, 5 * mib});
    CHECK(analysis.slots_for_99_percent == 4 && analysis.slots_for_all_steps == 4);
    const auto& rows = analysis.rows;
    CHECK(rows.size() == 3);
    CHECK(rows[0].freed_bytes_per_layer == 0 && rows[0].extra_core_per_layer == 0);
    CHECK(rows[0].single_wave_percent() == 100 && rows[0].cold_loads == 7);
    CHECK(rows[1].slots == 2 && rows[1].steps == 3 && rows[1].single_wave_steps == 1);
    CHECK(std::abs(rows[1].single_wave_percent() - 100.0 / 3) < 1e-8);
    CHECK(rows[1].max_waves == 2 && rows[1].cold_loads == 7);
    CHECK(rows[1].mean_waves == 5.0 / 3 && rows[1].mean_layer_waves == 8.0 / 6);
    CHECK(rows[1].freed_mib_per_layer() == 6 && rows[1].extra_core_per_layer == 1);
    CHECK(rows[2].max_waves == 4 && rows[2].mean_waves == 3);
    CHECK(rows[2].single_wave_steps == 0 && rows[2].cold_loads == 9);
    CHECK(rows[2].freed_mib_per_layer() == 9 && rows[2].extra_core_per_layer == 1);
}

void capacity_threshold() {
    const std::array layers{Placement{}, Placement{}};
    const std::array<std::size_t, 1> sweep{2};
    std::vector<Batch> trace(200, consecutive(1, 2));
    trace[1] = consecutive(8, 8);
    const auto exact = analyze_trace(trace, layers, sweep, {30, 8, 16});
    CHECK(exact.slots_for_99_percent == 2 && exact.slots_for_all_steps == 64);
    CHECK(exact.rows.front().single_wave_percent() == 99.0);
    trace[4] = consecutive(1, 3);
    const auto below = analyze_trace(trace, layers, sweep, {30, 8, 16});
    CHECK(below.slots_for_99_percent == 3 && below.rows.front().single_wave_percent() == 98.0);

    const std::array<std::uint8_t, 2> cpu{1, 0};
    const std::array fixed{Placement{{}, cpu}};
    trace.assign(100, consecutive(1, 1));
    const std::array<std::size_t, 1> zero{0};
    CHECK(analyze_trace(trace, fixed, zero, {2, 8, 16}).slots_for_99_percent == 0);
    trace[0] = consecutive(1, 1, 1);
    CHECK(analyze_trace(trace, fixed, sweep, {2, 8, 16}).slots_for_99_percent == 1);
}

template<class Error = std::invalid_argument, class F>
void check_throws(F call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

void invalid_trace() {
    const std::array layers{Placement{}, Placement{}};
    const std::array trace{consecutive(1, 1), consecutive(1, 1)};
    const std::array<std::size_t, 1> slots{1};
    const std::array<std::size_t, 1> zero{0};
    constexpr MemoryBudget budget{2, 1, 2};
    check_throws([&] { (void)analyze_trace({}, layers, slots, budget); });
    check_throws([&] { (void)analyze_trace(trace, {}, slots, budget); });
    check_throws([&] { (void)analyze_trace(trace, layers, {}, budget); });
    check_throws([&] { (void)analyze_trace(std::span{trace}.first(1), layers, slots, budget); });
    check_throws([&] { (void)analyze_trace(trace, layers, slots, {2, 1, 0}); });
    check_throws([&] { (void)analyze_trace(trace, layers, slots, {0, 1, 2}); });
    check_throws([&] { (void)analyze_trace(trace, layers, zero, budget); });
    check_throws<std::overflow_error>([&] {
        (void)analyze_trace(trace, layers, slots, {3, UINT64_MAX, 2});
    });
}

void fuzz_100000() {
    std::mt19937 rng(0xc001d00du);
    std::array<Resident, 72> storage;
    std::array<ExpertId, 128> experts;
    std::array<Slot, 128> core;
    std::array<std::uint8_t, 128> cpu;
    std::array<Slot, 72> order;
    std::iota(experts.begin(), experts.end(), 0u);
    std::iota(order.begin(), order.end(), Slot{0});
    for (unsigned round = 0; round < 100000; ++round) {
        try {
            const auto slots = round % 10 == 0 ? rng() % 73 : 1 + rng() % 24;
            DynamicCache cache(std::span{storage}.first(slots));
            std::shuffle(experts.begin(), experts.end(), rng);
            std::iota(order.begin(), order.end(), Slot{0});
            std::shuffle(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(slots), rng);
            const auto occupied = rng() % (slots + 1);
            for (std::size_t i = 0; i < occupied; ++i) {
                CHECK(cache.seed(order[i], experts[i]));
            }

            const auto core_rate = rng() % 5;
            const auto cpu_rate = rng() % 4;
            for (std::size_t i = 0; i < core.size(); ++i) {
                core[i] = slots == 0 || rng() % 10 < core_rate ? i : no_slot;
                cpu[i] = static_cast<std::uint8_t>(rng() % 10 < cpu_rate);
            }
            const auto pool = 1 + rng() % experts.size();
            Batch batch{1 + rng() % 8, 1 + rng() % 8};
            if (round % 2 == 0) {
                batch.tokens = 5 + rng() % 4;
                batch.top_k = 6 + rng() % 3;
            }
            for (std::size_t t = 0; t < batch.tokens; ++t) {
                for (std::size_t k = 0; k < batch.top_k; ++k) {
                    batch.expert_ids[t][k] = static_cast<ExpertId>(rng() % pool);
                }
            }
            run_checked(batch, {core, cpu}, cache);
        } catch (const std::exception& e) {
            throw std::runtime_error("fuzz round " + std::to_string(round) + ": " + e.what());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    const Test tests[]{
        {"all_cold", all_cold}, {"mixed_placement", mixed_placement},
        {"duplicates", duplicates}, {"pinned_boundary", pinned_boundary},
        {"all_pinned", all_pinned}, {"no_dynamic_slots", no_dynamic_slots},
        {"lru_replay", lru_replay}, {"large_cache", large_cache},
        {"sparse_ids", sparse_ids}, {"invalid_inputs", invalid_inputs},
        {"reclaim_sweep", reclaim_sweep}, {"capacity_threshold", capacity_threshold},
        {"invalid_trace", invalid_trace},
        {"fuzz_100000", fuzz_100000}
    };
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            try {
                test.run();
                return 0;
            } catch (const std::exception& e) {
                std::cerr << test.name << " failed: " << e.what() << '\n';
                return 1;
            }
        }
    }
    std::cerr << "expected one registered test name\n";
    return 2;
}
