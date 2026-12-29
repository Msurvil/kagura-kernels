#include <wddm_vram/dxgi.hpp>

#include "test.hpp"

#include <initializer_list>
#include <limits>
#include <string_view>

namespace {

using namespace wddm_vram;

constexpr auto full = Budget::from_mib(24576);
constexpr Reservations live{14336, 4096, 2048, 1024, 512};
constexpr MiB used = 22016;
static_assert(live.total_mib() == used);
constexpr Config policy{.min_moe_mib = 1536, .min_kv_mib = 3072};

constexpr Budget limit(MiB watermark) {
    return Budget::from_mib(watermark + policy.reserve_headroom_mib);
}

Guard make_guard(Config config = policy, Reservations existing = live) {
    const auto guard = Guard::create(config, existing);
    CHECK(guard);
    return *guard;
}

void expect(const Decision& result, Status status, std::initializer_list<Resize> expected = {}) {
    CHECK(result.status == status);
    CHECK(result.actions().size() == expected.size());
    std::size_t index = 0;
    for (auto action : expected) {
        CHECK(result.actions()[index] == action);
        ++index;
    }
}

void configuration() {
    CHECK(Guard::create());
    CHECK(!Guard::create(Config{.capacity_mib = 0}));
    CHECK(!Guard::create(Config{.reserve_headroom_mib = 0}));
    CHECK(!Guard::create(Config{.reserve_headroom_mib = 24577}));
    CHECK(!Guard::create(Config{.moe_slot_mib = 0}));
    CHECK(!Guard::create(Config{.kv_block_mib = 0}));
    CHECK(!Guard::create(Config{.min_moe_mib = 1}, live));
    CHECK(!Guard::create(Config{.min_kv_mib = 1}, live));
    CHECK(!Guard::create(Config{.stable_samples = 0}));
    CHECK(!Guard::create(Config{.regrow_hysteresis_mib = 0}));
    CHECK(!Guard::create(Config{.regrow_step_mib = 127}));
    CHECK(!Guard::create(Config{.kv_block_mib = 256}));
    CHECK(!Guard::create(policy));
    CHECK(!Guard::create(policy, Reservations{.kv_mib = 3072, .moe_mib = 1408}));
    CHECK(!Guard::create(policy, Reservations{.kv_mib = 3056, .moe_mib = 1536}));
    CHECK(!Guard::create({}, Reservations{.moe_mib = 15}));
    CHECK(!Guard::create({}, Reservations{.kv_mib = 15}));
    CHECK(!Guard::create({}, Reservations{.weights_mib = 24577}));

    const auto exact = make_guard(Config{.reserve_headroom_mib = 24576}, {});
    expect(exact.check(full), Status::ready);
    expect(exact.check(full, {.weights_mib = 1}), Status::blocked);
    const auto imported = make_guard({}, Reservations{.weights_mib = 24576});
    expect(imported.check(full), Status::blocked);
}

void admission() {
    auto guard = make_guard();
    const Reservations request{256, 128, 256, 768, 128};
    const auto preview = guard.check(full, request);
    expect(preview, Status::ready);
    CHECK(preview.used_mib == used);
    CHECK(preview.watermark_mib == 23552);
    CHECK(guard.current() == live);
    expect(guard.try_reserve(full, request), Status::ready);
    CHECK(guard.current() == Reservations{14592, 4224, 2304, 1792, 640});
    CHECK(guard.target() == guard.current());
    CHECK(guard.current().total_mib() == 23552);
    expect(guard.check(full), Status::ready);
    const auto before = guard.current();
    expect(guard.try_reserve(full, {.scratch_mib = 1}), Status::shrink_required,
           {{Pool::graph_cache, 640, 639}});
    expect(guard.try_reserve(full, {.weights_mib = 1, .kv_mib = 1}), Status::invalid);
    expect(guard.try_reserve(full, {.moe_mib = 129, .graph_mib = 1}), Status::invalid);
    expect(guard.try_reserve(full, {.weights_mib = 25000}), Status::blocked);
    CHECK(guard.current() == before);
    CHECK(guard.target() == before);
    CHECK(guard.release(request));
    CHECK(guard.current() == live);
    CHECK(guard.target() == live);

    auto empty = make_guard({}, {});
    expect(empty.try_reserve(full, {.weights_mib = 23553}), Status::blocked);
    expect(empty.try_reserve(full, {.weights_mib = 23552}), Status::ready);
    expect(empty.try_reserve(full, {.graph_mib = 1}), Status::blocked);
}

void telemetry() {
    const auto guard = make_guard();
    const auto bytes = used * bytes_per_mib;
    const auto tight = (used + 1024) * bytes_per_mib;
    const Budget credited{tight, bytes, bytes};
    expect(guard.check(credited), Status::ready);
    expect(guard.check({tight - 1, bytes, bytes}), Status::shrink_required,
           {{Pool::graph_cache, 512, 511}});
    expect(guard.check({tight, bytes + 1, bytes}), Status::shrink_required,
           {{Pool::graph_cache, 512, 511}});
    CHECK(guard.check({tight, bytes, bytes - bytes_per_mib - 1}).watermark_mib == used - 2);
    CHECK(guard.check(Budget::from_mib(30000, 12)).watermark_mib == 23540);
    CHECK(guard.check(Budget::from_mib(18000, 12)).watermark_mib == 16964);
    expect(guard.check({tight, bytes - 1, bytes}), Status::invalid);
    expect(guard.check({tight, bytes + 1, bytes + 1}), Status::invalid);

    const auto empty = make_guard({}, {});
    expect(empty.check(Budget::from_mib(1024)), Status::ready);
    expect(empty.check(Budget::from_mib(1024, 1)), Status::blocked);
    expect(empty.check({}), Status::blocked);
    expect(empty.check({full.local_budget_bytes, 1, 1}), Status::invalid);
}

void accounting() {
    auto guard = make_guard();
    CHECK(!guard.release({.weights_mib = 1, .kv_mib = 1040}));
    CHECK(!guard.release({.moe_mib = 640}));
    CHECK(!guard.release({.weights_mib = 14337}));
    CHECK(!guard.release({.graph_mib = 513}));
    CHECK(!guard.release({.scratch_mib = 1025}));
    CHECK(!guard.release({.moe_mib = 1}));
    CHECK(!guard.release({.kv_mib = 1}));
    CHECK(guard.current() == live);
    CHECK(guard.target() == live);
    CHECK(guard.confirm_shrink({Pool::kv_tail, 4096, 3840}));
    CHECK(guard.release({14336, 768, 512, 1024, 512}));
    CHECK(guard.current() == Reservations{0, 3072, 1536, 0, 0});
    CHECK(guard.target() == Reservations{0, 3328, 1536, 0, 0});
    CHECK(!guard.release({.kv_mib = 16}));
    guard.forget_regrowth();
    CHECK(guard.target() == guard.current());
    for (int i = 0; i < 10; ++i) {
        expect(guard.poll(full), Status::ready);
    }
}

void shrink_order() {
    const auto guard = make_guard();
    constexpr Resize graph{Pool::graph_cache, 512, 0};
    constexpr Resize slots{Pool::moe_slots, 2048, 1536};
    constexpr Resize kv{Pool::kv_tail, 4096, 3072};
    expect(guard.check(limit(used)), Status::ready);
    expect(guard.check(limit(used - 512)), Status::shrink_required, {graph});
    expect(guard.check(limit(used - 513)), Status::shrink_required,
           {graph, {Pool::moe_slots, 2048, 1920}});
    expect(guard.check(limit(used - 640)), Status::shrink_required,
           {graph, {Pool::moe_slots, 2048, 1920}});
    expect(guard.check(limit(used - 641)), Status::shrink_required,
           {graph, {Pool::moe_slots, 2048, 1792}});
    expect(guard.check(limit(used - 1024)), Status::shrink_required, {graph, slots});
    expect(guard.check(limit(used - 1025)), Status::shrink_required,
           {graph, slots, {Pool::kv_tail, 4096, 4080}});
    expect(guard.check(limit(used - 2048)), Status::shrink_required, {graph, slots, kv});
    expect(guard.check(limit(used - 2049)), Status::blocked, {graph, slots, kv});
    CHECK(guard.current() == live);

    const Config odd{.moe_slot_mib = 57, .min_moe_mib = 57,
                     .kv_block_mib = 9, .min_kv_mib = 9};
    const auto sparse = make_guard(odd, {100, 45, 57, 0, 0});
    expect(sparse.check(limit(192)), Status::shrink_required, {{Pool::kv_tail, 45, 27}});
}

void blocked() {
    auto guard = make_guard();
    const Reservations impossible{.weights_mib = 3585};
    expect(guard.try_reserve(full, impossible), Status::blocked);
    expect(guard.try_reserve(limit(used - 7), impossible), Status::blocked,
           {{Pool::graph_cache, 512, 505}});
    CHECK(guard.current() == live);
    CHECK(guard.target() == live);

    const auto result = guard.poll({});
    expect(result, Status::blocked, {{Pool::graph_cache, 512, 0},
                                    {Pool::moe_slots, 2048, 1536},
                                    {Pool::kv_tail, 4096, 3072}});
    for (const auto action : result.actions()) {
        CHECK(guard.confirm_shrink(action));
    }
    expect(guard.poll({}), Status::blocked);
    CHECK(guard.current() == Reservations{14336, 3072, 1536, 1024, 0});
    expect(guard.check(limit(19968)), Status::ready);
    CHECK(guard.target() == live);
}

void confirmation() {
    auto guard = make_guard();
    CHECK(!guard.confirm_shrink({Pool::graph_cache, 512, 513}));
    CHECK(!guard.confirm_shrink({Pool::graph_cache, 512, 512}));
    CHECK(!guard.confirm_shrink({Pool::moe_slots, 2048, 1408}));
    CHECK(!guard.confirm_shrink({Pool::moe_slots, 2048, 2047}));
    CHECK(!guard.confirm_shrink({Pool::kv_tail, 4096, 3056}));
    CHECK(!guard.confirm_shrink({Pool::kv_tail, 4096, 4095}));
    CHECK(!guard.confirm_shrink({static_cast<Pool>(99), 128, 0}));
    const Reservations request{.scratch_mib = 2561};
    const auto plan = guard.try_reserve(full, request);
    expect(plan, Status::shrink_required, {{Pool::graph_cache, 512, 0},
                                         {Pool::moe_slots, 2048, 1536},
                                         {Pool::kv_tail, 4096, 4080}});
    CHECK(guard.current() == live);
    CHECK(guard.confirm_shrink(plan.actions()[0]));
    CHECK(!guard.confirm_shrink(plan.actions()[0]));
    // A failed second eviction leaves both slots and KV charged.
    expect(guard.try_reserve(full, request), Status::shrink_required,
           {plan.actions()[1], plan.actions()[2]});
    CHECK(guard.confirm_shrink(plan.actions()[1]));
    CHECK(guard.confirm_shrink(plan.actions()[2]));
    // A new external allocation can invalidate the original plan.
    expect(guard.try_reserve(Budget::from_mib(24576, 16), request), Status::shrink_required,
           {{Pool::kv_tail, 4080, 4064}});
    expect(guard.try_reserve(full, request), Status::ready);
    CHECK(guard.current() == Reservations{14336, 4080, 1536, 3585, 0});
    CHECK(guard.target() == Reservations{14336, 4096, 2048, 3585, 512});
    CHECK(guard.release(request));
    CHECK(guard.target() == live);
}

void hysteresis() {
    auto guard = make_guard();
    CHECK(guard.confirm_shrink({Pool::graph_cache, 512, 0}));
    constexpr MiB low = used - 512 + policy.regrow_hysteresis_mib;
    for (int cycle = 0; cycle < 1000; ++cycle) {
        for (int i = 0; i < 3; ++i) {
            expect(guard.poll(limit(low + 1)), Status::ready);
        }
        expect(guard.poll(limit(low)), Status::ready);
        CHECK(guard.current().graph_mib == 0);
    }
    for (int i = 0; i < 10; ++i) {
        expect(guard.check(full), Status::ready);
    }
    expect(guard.poll(full), Status::ready);
    expect(guard.poll(full), Status::ready);
    expect(guard.poll(full), Status::ready);
    expect(guard.poll({0, 0, 1}), Status::invalid);
    for (int i = 0; i < 3; ++i) {
        expect(guard.poll(full), Status::ready);
    }
    expect(guard.poll(limit(used - 513)), Status::shrink_required, {{Pool::moe_slots, 2048, 1920}});
    expect(guard.poll(full), Status::ready);
    expect(guard.poll(limit(low + 17)), Status::ready);
    expect(guard.poll(full), Status::ready);
    expect(guard.poll(full), Status::regrown, {{Pool::graph_cache, 0, 17}});
    CHECK(guard.current().graph_mib == 17);
    for (int i = 0; i < 100; ++i) {
        expect(guard.poll(limit(low + 17)), Status::ready);
    }

    // A whole slot must fit in addition to the dead band.
    guard = make_guard();
    CHECK(guard.confirm_shrink({Pool::moe_slots, 2048, 1920}));
    CHECK(guard.confirm_shrink({Pool::graph_cache, 512, 0}));
    for (int i = 0; i < 32; ++i) {
        expect(guard.poll(limit(low - 1)), Status::ready);
    }
    for (int i = 0; i < 3; ++i) {
        expect(guard.poll(limit(low)), Status::ready);
    }
    expect(guard.poll(limit(low)), Status::regrown, {{Pool::moe_slots, 1920, 2048}});
}

// Exhaust all budget pairs on a small_cfg device. An increase must survive a drop
// of the entire hysteresis band from either supporting observation.
void watermark_sweep() {
    constexpr Config small_cfg{.capacity_mib = 64, .reserve_headroom_mib = 5,
                           .moe_slot_mib = 4, .min_moe_mib = 4,
                           .kv_block_mib = 3, .min_kv_mib = 3,
                           .regrow_hysteresis_mib = 6, .regrow_step_mib = 7,
                           .stable_samples = 2};
    constexpr Reservations start{16, 12, 12, 4, 9};
    constexpr Resize changes[] = {{Pool::graph_cache, 9, 0}, {Pool::moe_slots, 12, 4},
                                  {Pool::kv_tail, 12, 3}};
    auto base = make_guard(small_cfg, start);
    for (const auto change : changes) {
        CHECK(base.confirm_shrink(change));
        const MiB unit = change.pool == Pool::graph_cache ? 1
                         : change.pool == Pool::moe_slots ? 4 : 3;
        const auto threshold = base.current().total_mib() + small_cfg.reserve_headroom_mib
                               + small_cfg.regrow_hysteresis_mib + unit;
        for (MiB first = 0; first <= small_cfg.capacity_mib; ++first) {
            for (MiB second = 0; second <= small_cfg.capacity_mib; ++second) {
                auto guard = base;
                CHECK(guard.poll(Budget::from_mib(first)).status != Status::regrown);
                const auto result = guard.poll(Budget::from_mib(second));
                const MiB lower = first < second ? first : second;
                if (lower < threshold) {
                    CHECK(result.status != Status::regrown);
                    CHECK(guard.current() == base.current());
                } else {
                    CHECK(result.status == Status::regrown);
                    CHECK(result.actions().size() == 1);
                    CHECK(result.actions()[0].pool == change.pool);
                    const auto drop = Budget::from_mib(lower - small_cfg.regrow_hysteresis_mib);
                    expect(guard.poll(drop), Status::ready);
                }
            }
        }
    }
}

void recovery() {
    auto guard = make_guard();
    const auto plan = guard.poll(limit(used - 2048));
    CHECK(plan.actions().size() == 3);
    for (auto action : plan.actions()) {
        CHECK(guard.confirm_shrink(action));
    }

    for (int step = 0; step < 16; ++step) {
        const auto before = guard.current();
        for (int sample = 0; sample < 3; ++sample) {
            expect(guard.poll(full), Status::ready);
            CHECK(guard.current() == before);
        }
        const auto growth = guard.poll(full);
        if (step < 8) {
            expect(growth, Status::regrown, {{Pool::kv_tail, before.kv_mib, before.kv_mib + 128}});
        } else if (step < 12) {
            expect(growth, Status::regrown, {{Pool::moe_slots, before.moe_mib, before.moe_mib + 128}});
        } else {
            expect(growth, Status::regrown,
                   {{Pool::graph_cache, before.graph_mib, before.graph_mib + 128}});
        }
        CHECK(guard.current().total_mib() == before.total_mib() + 128);
        CHECK(guard.target() == live);
    }
    CHECK(guard.current() == live);
    for (int i = 0; i < 20; ++i) {
        expect(guard.poll(full), Status::ready);
    }

    CHECK(guard.confirm_shrink({Pool::kv_tail, 4096, 4080}));
    for (int i = 0; i < 3; ++i) {
        expect(guard.poll(full), Status::ready);
    }
    const auto attempt = guard.poll(full);
    expect(attempt, Status::regrown, {{Pool::kv_tail, 4080, 4096}});
    CHECK(guard.confirm_shrink(attempt.actions()[0].reversed()));
    CHECK(guard.current().kv_mib == 4080);
    CHECK(guard.target() == live);
    expect(guard.poll(full), Status::ready);
    expect(guard.poll(full), Status::ready);
    expect(guard.try_reserve(full, {.scratch_mib = 1}), Status::ready);
    expect(guard.poll(full), Status::ready);
    expect(guard.poll(full), Status::ready);
    CHECK(guard.release({.scratch_mib = 1}));
    expect(guard.poll(full), Status::ready);
    expect(guard.poll(full), Status::ready);
}

void extremes() {
    constexpr MiB max = std::numeric_limits<MiB>::max();
    constexpr auto huge = std::numeric_limits<std::uint64_t>::max();
    constexpr Reservations overflow{max, max, max, max, max};
    static_assert(overflow.total_mib() == 5ULL * max);
    constexpr Config large{.capacity_mib = max, .reserve_headroom_mib = 1,
                           .moe_slot_mib = 1, .kv_block_mib = 1};
    CHECK(!Guard::create(large, overflow));
    auto guard = make_guard(large, {});
    expect(guard.try_reserve({huge}, overflow), Status::blocked);
    expect(guard.try_reserve({huge}, {.weights_mib = max}), Status::blocked);
    expect(guard.try_reserve({huge}, {.graph_mib = max - 1}), Status::ready);
    expect(guard.check({huge, huge, 0}), Status::blocked, {{Pool::graph_cache, max - 1, 0}});
    CHECK(guard.confirm_shrink({Pool::graph_cache, max - 1, 0}));
    expect(guard.try_reserve({huge}, {.graph_mib = 2}), Status::invalid);
    CHECK(guard.current() == Reservations{});
    guard.forget_regrowth();
    expect(guard.try_reserve({huge}, {.graph_mib = 2}), Status::ready);
    CHECK(guard.check({huge, huge, 2 * bytes_per_mib}).watermark_mib == 0);
    CHECK(guard.check({huge}).watermark_mib == max - 1);
    auto single = large;
    single.moe_slot_mib = max;
    single.regrow_step_mib = max;
    auto giant = make_guard(single, {.moe_mib = max});
    expect(giant.check({huge}), Status::shrink_required, {{Pool::moe_slots, max, 0}});
    expect(giant.check({huge, huge, 0}), Status::blocked, {{Pool::moe_slots, max, 0}});
}

} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"configuration", configuration}, {"admission", admission}, {"telemetry", telemetry},
        {"accounting", accounting}, {"shrink_order", shrink_order}, {"blocked", blocked},
        {"confirmation", confirmation}, {"hysteresis", hysteresis},
        {"watermark_sweep", watermark_sweep}, {"recovery", recovery},
        {"extremes", extremes}, {"chaos_100k", chaos_100k}
    };
    if (argc == 2) {
        for (const auto& test : tests) {
            if (test.name == argv[1]) {
                test.run();
                return EXIT_SUCCESS;
            }
        }
    }
    std::fprintf(stderr, "Expected a known test name\n");
    return EXIT_FAILURE;
}
