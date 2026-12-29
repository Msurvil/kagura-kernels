#include "support.hpp"

#include <array>

int main() {
    hot_lfu::Cache cache({10, 3, 8, 0});
    CHECK(cache.seed(7) == 0);
    CHECK(cache.seed(4) == 1);
    CHECK(cache.seed(8) == 2);
    CHECK(cache.telemetry().hit_rate() == 0.0);

    std::array ids{7, 3, 2, 4, 2, 3, 5, 2, 5, 9, 7};
    std::array<int, 12> slots{};
    slots.back() = 42;
    std::array<hot_lfu::Candidate, 5> ranked{};
    ranked[3].expert = 100;
    CHECK(cache.probe_batch(ids, slots, ranked) == 3);
    CHECK(slots == std::array{0, -1, -1, 1, -1, -1, -1, -1, -1, -1, 0, 42});
    CHECK(ranked[0].expert == 2 && ranked[0].frequency == 3 && ranked[0].last_use == 11);
    CHECK(ranked[1].expert == 5 && ranked[1].frequency == 2 && ranked[1].last_use == 12);
    CHECK(ranked[2].expert == 3 && ranked[2].frequency == 2 && ranked[2].last_use == 9);
    CHECK(ranked[3].expert == 100);
    CHECK(cache.victim_slot() == 2);
    CHECK(cache.resident_count() == 3 && cache.ghost_count() == 4);
    auto stats = cache.telemetry();
    CHECK(stats.gpu_hits == 3 && stats.cpu_misses == 8 && stats.ghost_rejections == 4);
    CHECK(stats.promotions == 0 && stats.evictions == 0);
    CHECK(stats.hit_rate() == 3.0 / 11.0);

    // One available output. A previous stronger ghost outside this batch is omitted.
    std::array in_place{3, 9, 5, 7};
    CHECK(cache.probe_batch(in_place, in_place, std::span{ranked}.first(1)) == 1);
    CHECK(in_place == std::array{-1, -1, -1, 0});
    CHECK(ranked[0].expert == 5 && ranked[0].frequency == 3);
    CHECK(cache.probe_batch({}, {}, ranked) == 0);
    CHECK(cache.check_invariants());

    // A later hit raises the minimum cost. Earlier misses now tie the victim.
    hot_lfu::Cache raised({3, 1, 2, 0});
    CHECK(raised.seed(0) == 0);
    CHECK(raised.probe_batch(std::array{1, 1, 0}, slots, ranked) == 0);
    CHECK(raised.telemetry().ghost_rejections == 1);
    CHECK(!raised.promote(1));
    CHECK(raised.check_invariants());
}
