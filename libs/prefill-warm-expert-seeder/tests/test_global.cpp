#include "check.hpp"
#include "warm_seeder/seeder.hpp"

#include <limits>

namespace ws = warm_seeder;

int main() {
    ws::Histogram histogram(4, 4, 4, ws::Weighting::uniform());
    const ws::WarmSeeder seeder(4, {{0, 2, {}}, {1, 6, {2}}, {1, 1, {}}, {0, 5, {3, 1, 0, 2}}});
    CHECK(seeder.limits()[1].max_seeds == 3 && seeder.limits()[3].max_seeds == 0);
    test::add(histogram, 0, 0, 1, 10);
    test::add(histogram, 0, 1, 3, 9);
    test::add(histogram, 0, 2, 0, 8);
    test::add(histogram, 1, 0, 2, 100);
    test::add(histogram, 1, 1, 3, 4);
    test::add(histogram, 1, 2, 1, 3);
    test::add(histogram, 1, 3, 1, 2);
    test::add(histogram, 2, 0, 2, 1);

    CHECK(test::throws([&] { seeder.global(histogram, 1); }));
    CHECK(seeder.global(histogram, 2) == ws::SeedPlan{{}, {1}, {2}, {}});
    CHECK(seeder.global(histogram, 3) == ws::SeedPlan{{1}, {1}, {2}, {}});
    CHECK(seeder.global(histogram, 5) == ws::SeedPlan{{1, 3}, {1, 3}, {2}, {}});
    CHECK(seeder.global(histogram, 3, ws::Ranking::frequency) ==
          ws::SeedPlan{{0}, {1}, {2}, {}});
    CHECK(seeder.global(histogram, std::numeric_limits<std::size_t>::max()) ==
          ws::SeedPlan{{1, 3}, {1, 3, 0}, {2}, {}});

    const ws::WarmSeeder uncapped(4, std::vector<ws::LayerLimits>(4));
    CHECK(uncapped.global(histogram, 0) == ws::SeedPlan{{}, {}, {}, {}});
    histogram.clear();
    for (int repeat = 0; repeat < 50; ++repeat) {
        CHECK(seeder.global(histogram, 4) == ws::SeedPlan{{0, 1}, {0}, {0}, {}});
        CHECK(uncapped.global(histogram, 6) == ws::SeedPlan{{0, 1, 2, 3}, {0, 1}, {}, {}});
    }
}
