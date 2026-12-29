#include "support.hpp"

#include <array>

int main() {
    hot_lfu::Cache cache({12, 2, 3, 0});
    CHECK(!cache.promote(0));
    CHECK(test::one(cache, 1) == -1);
    const auto fill = cache.promote(1);
    CHECK(fill.slot == 0 && fill.evicted == -1);
    CHECK(!cache.promote(1));
    CHECK(cache.seed(2) == 1);
    CHECK(cache.victim_slot() == 0);

    // A scan of unique cold experts cannot displace either resident.
    for (int id = 3; id < 12; ++id) {
        CHECK(test::one(cache, id) == -1 && !cache.promote(id));
        CHECK(cache.slot_of(1) == 0 && cache.slot_of(2) == 1);
        CHECK(cache.check_invariants());
    }
    CHECK(cache.ghost_count() == 3 && cache.ghost_frequency(8) == 0);
    CHECK(cache.ghost_frequency(9) == 1);
    CHECK(test::one(cache, 9) == -1 && test::one(cache, 0) == -1);
    CHECK(cache.ghost_frequency(10) == 0 && cache.ghost_frequency(9) == 2);

    const auto replacement = cache.promote(9);
    CHECK(replacement.slot == 0 && replacement.evicted == 1);
    CHECK(cache.ghost_frequency(1) == 1 && cache.slot_of(1) == -1);
    CHECK(cache.slot(0).frequency == 2 && cache.ghost_frequency(9) == 0);
    CHECK(cache.victim_slot() == 1);
    CHECK(test::one(cache, 1) == -1);
    CHECK(cache.promote(1).evicted == 2);
    CHECK(cache.victim_slot() == 0);
    CHECK(test::one(cache, 2) == -1 && !cache.promote(2));
    CHECK(test::one(cache, 2) == -1 && cache.promote(2).evicted == 9);
    CHECK(cache.ghost_frequency(9) == 2);
    const auto stats = cache.telemetry();
    CHECK(stats.gpu_hits == 0 && stats.cpu_misses == 15);
    CHECK(stats.promotions == 4 && stats.evictions == 3 && stats.ghost_rejections == 11);
    CHECK(cache.check_invariants());

    // A one-entry history can forget a strong miss before the batch ends.
    hot_lfu::Cache tiny({4, 1, 1, 0});
    CHECK(tiny.seed(0) == 0);
    std::array<int, 5> out{};
    std::array<hot_lfu::Candidate, 2> ranked{};
    CHECK(tiny.probe_batch(std::array{2, 2, 2, 1, 1}, out, ranked) == 1);
    CHECK(ranked[0].expert == 1 && ranked[0].frequency == 2);
    CHECK(!tiny.promote(2));
    CHECK(tiny.promote(1).evicted == 0);
    CHECK(tiny.ghost_count() == 1 && tiny.ghost_frequency(0) == 1);
    CHECK(tiny.check_invariants());
}
