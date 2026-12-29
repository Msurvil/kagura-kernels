#include <wddm_vram/guard.hpp>

#include "test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <random>

namespace {
using namespace wddm_vram;

constexpr Config config{.reserve_headroom_mib = 1536, .moe_slot_mib = 96, .min_moe_mib = 384,
                        .kv_block_mib = 24, .min_kv_mib = 3072, .regrow_hysteresis_mib = 320,
                        .regrow_step_mib = 384, .stable_samples = 3};
constexpr Reservations initial{14000, 4608, 1536, 512, 896};

constexpr int jitter(std::mt19937::result_type bits) noexcept {
    return std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(bits));
}

// Deliberately slow oracle. Remove one unit at a time, with no rounding formula.
void check_plan(const Decision& result, Reservations now, MiB request, int limit) {
    const auto total = static_cast<int>(now.total_mib());
    const int fixed = static_cast<int>(now.weights_mib + now.scratch_mib +
                                       config.min_moe_mib + config.min_kv_mib);
    CHECK(result.used_mib == now.total_mib());
    CHECK(result.watermark_mib == static_cast<MiB>(std::max(0, limit)));

    const int batch = static_cast<int>(request);
    if (total + batch <= limit) {
        CHECK(result.status == Status::ready);
        CHECK(result.actions().empty());
        return;
    }
    const bool blocked = fixed + batch > limit;
    CHECK(result.status == (blocked ? Status::blocked : Status::shrink_required));
    int excess = total + (blocked ? 0 : batch) - limit;
    std::size_t index = 0;
    const auto consume = [&](Pool pool, MiB before, MiB floor, MiB unit) {
        MiB after = before;
        while (excess > 0 && after > floor) {
            after -= unit;
            excess -= static_cast<int>(unit);
        }
        if (after != before) {
            CHECK(index < result.actions().size());
            CHECK(result.actions()[index] == Resize{pool, before, after});
            ++index;
        }
    };
    consume(Pool::graph_cache, now.graph_mib, 0, 1);
    consume(Pool::moe_slots, now.moe_mib, config.min_moe_mib, config.moe_slot_mib);
    consume(Pool::kv_tail, now.kv_mib, config.min_kv_mib, config.kv_block_mib);
    CHECK(index == result.actions().size());
}

// Only permit an increase supported by every sample in the recovery window.
struct RecoveryWindow {
    std::array<int, config.stable_samples> room{};
    std::size_t count = 0;

    void observe(int limit, const Decision& result, Reservations& now) {
        const auto total = static_cast<int>(now.total_mib());
        const int slack = limit - total - static_cast<int>(config.regrow_hysteresis_mib);
        const auto pool = now.kv_mib < initial.kv_mib ? Pool::kv_tail
                          : now.moe_mib < initial.moe_mib ? Pool::moe_slots : Pool::graph_cache;
        const auto field = pool == Pool::kv_tail ? &Reservations::kv_mib
                           : pool == Pool::moe_slots ? &Reservations::moe_mib : &Reservations::graph_mib;
        const auto unit = pool == Pool::kv_tail ? config.kv_block_mib
                          : pool == Pool::moe_slots ? config.moe_slot_mib : MiB{1};
        if (now.*field == initial.*field || slack < static_cast<int>(unit)) {
            count = 0;
        } else {
            room[count++] = slack;
        }
        if (count < room.size()) {
            check_plan(result, now, 0, limit);
            return;
        }
        CHECK(result.status == Status::regrown);
        CHECK(result.actions().size() == 1);
        CHECK(result.used_mib == now.total_mib());
        CHECK(result.watermark_mib == static_cast<MiB>(limit));
        const auto minimum = static_cast<MiB>(*std::min_element(room.begin(), room.end()));
        const MiB before = now.*field;
        const MiB available = std::min(config.regrow_step_mib, minimum);
        while (now.*field < initial.*field && now.*field - before + unit <= available) {
            now.*field += unit;
        }
        CHECK(result.actions()[0] == Resize{pool, before, now.*field});
        CHECK(now.total_mib() + config.regrow_hysteresis_mib <= static_cast<MiB>(limit));
        count = 0;
    }
};
} // namespace

void chaos_100k() {
    using namespace wddm_vram;
    std::mt19937 random(0x24D00D);
    auto guard = Guard::create(config, initial);
    CHECK(guard);
    Reservations now = initial;
    RecoveryWindow window;
    int admitted = 0;
    int shrinks = 0;
    int blocked = 0;
    int regrows = 0;
    int recovered = 0;
    for (int step = 0; step < 100000; ++step) {
        const int phase = step % 100;
        const bool noisy = phase < 40;
        const bool oscillating = phase >= 88;
        if ((phase == 40 || (noisy && random() % 8 == 0)) && now.scratch_mib > initial.scratch_mib) {
            CHECK(guard->release({.scratch_mib = now.scratch_mib - initial.scratch_mib}));
            now.scratch_mib = initial.scratch_mib;
            window.count = 0;
        }
        MiB local = noisy ? 19000 + static_cast<MiB>(random() % 7500) : 24576;
        MiB other = static_cast<MiB>(random() % (noisy ? 2500 : 256));
        if (oscillating) {
            local = static_cast<MiB>(static_cast<int>(now.total_mib()) + 1536 + jitter(random()));
            other = 0;
        }
        if (noisy && random() % 200 == 0) {
            local = 0;
        }
        const int limit = static_cast<int>(std::min(local, config.capacity_mib))
                          - static_cast<int>(other + config.reserve_headroom_mib);
        const auto credit = now.total_mib() * bytes_per_mib / (1 + random() % 5);
        const auto extra = other == 0 ? 0 : other * bytes_per_mib - random() % bytes_per_mib;
        const Budget snapshot{local * bytes_per_mib + random() % bytes_per_mib, credit + extra, credit};

        const MiB request = noisy && random() % 4 == 0 ? 1 + random() % 2048 : 0;
        const auto preview = guard->check(snapshot, {.scratch_mib = request});
        check_plan(preview, now, request, limit);
        CHECK(guard->current() == now);
        const auto result = request ? guard->try_reserve(snapshot, {.scratch_mib = request})
                                    : guard->poll(snapshot);
        if (request) {
            check_plan(result, now, request, limit);
            window.count = 0;
            if (result.status == Status::ready) {
                now.scratch_mib += request;
                ++admitted;
            }
        } else {
            window.observe(limit, result, now);
        }
        if (result.status == Status::regrown) {
            ++regrows;
        } else if (result.status == Status::ready) {
            CHECK(static_cast<int>(now.total_mib()) <= limit);
        } else {
            CHECK(guard->current() == now);
            blocked += result.status == Status::blocked;
            shrinks += result.status == Status::shrink_required;
            for (const auto action : result.actions()) {
                if (random() % 5 == 0) {
                    break; // Eviction failed. Unfinished work stays reserved.
                }
                CHECK(guard->confirm_shrink(action));
                switch (action.pool) {
                case Pool::graph_cache: now.graph_mib = action.after_mib; break;
                case Pool::moe_slots: now.moe_mib = action.after_mib; break;
                case Pool::kv_tail: now.kv_mib = action.after_mib; break;
                }
            }
        }
        CHECK(guard->current() == now);
        auto target = initial;
        target.scratch_mib = now.scratch_mib;
        CHECK(guard->target() == target);
        if (phase == 87 && now == initial) {
            ++recovered;
        }
    }
    CHECK(admitted > 100 && shrinks > 1000 && blocked > 1000 && regrows > 1000);
    CHECK(recovered == 1000);
    std::printf("100000 steps, %d admissions, %d shrink plans, %d blocked, %d regrows, "
                "%d full recoveries\n", admitted, shrinks, blocked, regrows, recovered);
}
