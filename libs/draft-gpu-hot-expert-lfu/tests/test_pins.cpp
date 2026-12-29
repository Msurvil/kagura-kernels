#include "support.hpp"

#include <array>

int main() {
    hot_lfu::Cache cache({8, 3, 4, 5});
    CHECK(cache.seed(7, true) == 0);
    CHECK(cache.seed(6) == 1);
    CHECK(cache.seed(5, true) == 2);
    CHECK(cache.victim_slot() == 1);
    for (int n = 0; n < 200; ++n) {
        const int expert = n % 5;
        for (int k = 0; k < 5; ++k) CHECK(test::one(cache, expert) == -1);
        const auto change = cache.promote(expert);
        CHECK(change.slot == 1 && change.evicted == (n ? (n - 1) % 5 : 6));
        CHECK(cache.slot_of(7) == 0 && cache.slot(0).pinned);
        CHECK(cache.slot_of(5) == 2 && cache.slot(2).pinned);
        CHECK(cache.check_invariants());
    }
    CHECK(cache.telemetry().evictions == 200);
    CHECK(test::one(cache, 5) == 2 && cache.slot(2).frequency == 2);

    hot_lfu::Cache locked({4, 2, 1, 0});
    CHECK(locked.seed(2, true) == 0);
    CHECK(locked.victim_slot() == 1);
    CHECK(locked.seed(1, true) == 1 && locked.victim_slot() == -1);
    std::array<int, 8> requests{2, 1, 0, 0, 0, 0, 0, 0};
    std::array<hot_lfu::Candidate, 1> out{};
    CHECK(locked.probe_batch(requests, requests, out) == 0);
    CHECK(requests == std::array{0, 1, -1, -1, -1, -1, -1, -1});
    CHECK(!locked.promote(0));
    CHECK(locked.telemetry().ghost_rejections == 6);
    CHECK(locked.telemetry().promotions == 0 && locked.telemetry().hit_rate() == 0.25);
    CHECK(locked.check_invariants());
}
