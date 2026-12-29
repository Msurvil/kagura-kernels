#include "support.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

int main() {
    for (auto c : {hot_lfu::Config{0, 1, 1}, {-2, 1, 1}, {2, 3, 2}, {2, 1, 3},
                   {3, 0, 2}, {3, 1, 0}, {2, -1, 1}, {1, 1, -1}}) {
        CHECK(test::throws<std::invalid_argument>([c] { hot_lfu::Cache invalid(c); }));
    }

    hot_lfu::Cache cache({1, 1, 1, 0});
    CHECK(cache.slot(0).expert == -1 && cache.check_invariants());
    CHECK(test::one(cache, 0) == -1 && cache.ghost_count() == 1);
    CHECK(cache.seed(0) == 0 && cache.ghost_count() == 0);
    CHECK(cache.seed(0, true) == -1 && !cache.slot(0).pinned);
    std::array<int, 2> out{88, 99};
    CHECK(test::throws<std::invalid_argument>([&] {
        cache.probe_batch(std::array{0, 0, 0}, out, {});
    }));
    for (int id : {-1, 1, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
        CHECK(test::throws<std::out_of_range>([&] { (void)cache.seed(id); }));
        CHECK(test::throws<std::out_of_range>([&] { (void)cache.promote(id); }));
        CHECK(test::throws<std::out_of_range>([&] { (void)cache.slot(id); }));
        CHECK(test::throws<std::out_of_range>([&] { (void)cache.slot_of(id); }));
        CHECK(test::throws<std::out_of_range>([&] { (void)cache.ghost_frequency(id); }));
        CHECK(test::throws<std::out_of_range>([&] {
            cache.probe_batch(std::array{0, id}, out, {});
        }));
    }
    CHECK(out == std::array{88, 99});
    CHECK(cache.telemetry().gpu_hits == 0 && cache.slot(0).frequency == 1);
    CHECK(cache.check_invariants());

    // Cross every word in the score masks, including the saturated bucket.
    hot_lfu::Cache wide({10, 2, 8, 0});
    CHECK(wide.seed(0) == 0 && wide.seed(1) == 1);
    std::vector<int> batch;
    constexpr std::array scores{63, 64, 127, 128, 191, 192, 255, 300};
    for (int i = 0; i < 8; ++i) batch.insert(batch.end(), scores[i], 2 + i);
    std::array<hot_lfu::Candidate, 8> ranked{};
    CHECK(wide.probe_batch(batch, batch, ranked) == 8);
    for (int i = 0; i < 8; ++i) {
        CHECK(ranked[i].expert == 9 - i);
        CHECK(ranked[i].frequency == static_cast<unsigned>(i ? scores[7 - i] : 255));
    }
    CHECK(wide.promote(9).slot == 0);
    for (int i = 1; i < 255; ++i) {
        CHECK(wide.victim_slot() == 1);
        CHECK(test::one(wide, 1) == 1 && wide.check_invariants());
    }
    CHECK(wide.victim_slot() == 0 && !wide.promote(8));
    CHECK(test::one(wide, 9) == 0 && wide.slot(0).frequency == 255);
    CHECK(wide.victim_slot() == 1 && wide.check_invariants());

    // Moving a layer preserves the slot indices seen by the caller.
    std::vector<hot_lfu::Cache> layers;
    layers.push_back(std::move(wide));
    layers.push_back(std::move(cache));
    CHECK(layers[0].slot_of(9) == 0 && layers[0].check_invariants());
    CHECK(layers[1].slot_of(0) == 0 && layers[1].check_invariants());
    wide = std::move(layers[0]);
    CHECK(wide.victim_slot() == 1 && wide.telemetry().evictions == 1);
}
