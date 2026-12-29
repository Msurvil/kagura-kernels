#include "support.hpp"

#include <array>

int main() {
    hot_lfu::Cache cache({8, 3, 3, 6});
    for (int i = 0; i < 3; ++i) CHECK(cache.seed(i) == i);
    for (int id : {1, 1, 0, 2, 3, 4}) test::one(cache, id);
    CHECK(cache.slot(1).frequency == 3 && cache.slot(0).frequency == 2);
    CHECK(cache.victim_slot() == 0);
    CHECK(cache.ghost_count() == 2);

    // The oldest timestamp comes from a higher bucket before the merge.
    CHECK(test::one(cache, 4) == -1);
    CHECK(cache.slot(1).frequency == 1 && cache.slot(1).last_use == 5);
    CHECK(cache.victim_slot() == 1);
    CHECK(cache.ghost_count() == 1 && cache.ghost_frequency(4) == 1);
    CHECK(cache.ghost_frequency(3) == 0 && !cache.promote(4));
    CHECK(cache.check_invariants());

    // Aging counts experts, even across period boundaries within one batch.
    hot_lfu::Cache batches({5, 1, 4, 4});
    CHECK(batches.seed(0) == 0);
    std::array<int, 8> out{};
    std::array<hot_lfu::Candidate, 4> ranked{};
    CHECK(batches.probe_batch(std::array{1, 1, 1, 2, 3, 3, 3, 1}, out, ranked) == 2);
    CHECK(ranked[0].expert == 3 && ranked[0].frequency == 3);
    CHECK(ranked[1].expert == 1 && ranked[1].frequency == 2);
    CHECK(batches.ghost_frequency(2) == 0);
    CHECK(test::one(batches, 4) == -1);
    CHECK(!batches.promote(3) && !batches.promote(1));
    CHECK(batches.ghost_frequency(3) == 1 && batches.ghost_frequency(1) == 1);
    CHECK(batches.check_invariants());

    hot_lfu::Cache fastest({2, 1, 1, 1});
    CHECK(fastest.seed(0) == 0);
    for (int i = 0; i < 20; ++i) {
        CHECK(test::one(fastest, 1) == -1 && !fastest.promote(1));
        CHECK(fastest.check_invariants());
    }
}
