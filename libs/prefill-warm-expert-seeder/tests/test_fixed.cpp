#include "check.hpp"
#include "warm_seeder/seeder.hpp"

#include <array>

namespace ws = warm_seeder;

int main() {
    ws::Histogram histogram(3, 6, 5, ws::Weighting::exponential(1));
    const ws::WarmSeeder seeder(6, {{1, 3, {0, 4}}, {0, 5, {3}}, {0, 0, {}}});
    for (std::size_t pos = 0; pos < 3; ++pos) {
        test::add(histogram, 0, pos, 5);
    }
    test::add(histogram, 0, 3, 3);
    const std::array<ws::ExpertId, 3> ids{0, 4, 2};
    const std::array gates{1.0f, 1.0f, 0.5f};
    CHECK(histogram.add(0, {4, ids, gates}));
    test::add(histogram, 1, 0, 3);
    test::add(histogram, 1, 1, 4);
    test::add(histogram, 2, 4, 1);

    const std::array<std::size_t, 3> counts{3, 4, 0};
    CHECK(seeder.fixed(histogram, counts) == ws::SeedPlan{{2, 3, 5}, {4, 0, 1, 2}, {}});
    CHECK(seeder.fixed(histogram, counts, ws::Ranking::frequency) ==
          ws::SeedPlan{{5, 2, 3}, {4, 0, 1, 2}, {}});
    const std::array<std::size_t, 3> minima{1, 0, 0};
    CHECK(seeder.fixed(histogram, minima) == ws::SeedPlan{{2}, {}, {}});
    histogram.clear();
    CHECK(seeder.fixed(histogram, counts) == ws::SeedPlan{{1, 2, 3}, {0, 1, 2, 4}, {}});
    CHECK(test::throws([&] { seeder.fixed(histogram, std::array<std::size_t, 3>{0, 1, 0}); }));
    CHECK(test::throws([&] { seeder.fixed(histogram, std::array<std::size_t, 3>{4, 0, 0}); }));
    CHECK(test::throws([&] { seeder.fixed(histogram, {}); }));
}
