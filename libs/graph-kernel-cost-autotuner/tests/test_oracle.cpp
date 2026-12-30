#include "check.hpp"
#include "gkca/search.hpp"

#include <array>
#include <random>

namespace test {

constexpr unsigned count = 4 * 5 * 6;
using Costs = std::array<std::optional<gkca::Cost>, count>;

void compare(gkca::Search& search, const gkca::Grid& grid, const Costs& costs, bool full) {
    std::array<bool, count> seen{};
    unsigned evaluations = 0, winner = count;
    while (auto point = search.next()) {
        const unsigned id = (point->tile_m - 1) * 30 + (point->tile_n - 1) * 6 + point->unroll - 1;
        CHECK(id < count && !seen[id] && *point == grid.at(id));
        CHECK(search.next_index() == id);
        seen[id] = true;
        CHECK(search.observe(costs[id]));
        ++evaluations;
        winner = count;
        for (unsigned i = 0; i < count; ++i) {
            if (seen[i] && costs[i] && (winner == count || costs[i] < costs[winner])) {
                winner = i;
            }
        }
        const auto result = search.result();
        CHECK(result.evaluations == evaluations && result.best.has_value() == (winner < count));
        if (result.best) {
            CHECK(result.best->schedule == grid.at(winner) && result.best->cost == costs[winner]);
        }
    }
    CHECK(!search.next_index());
    if (full) {
        CHECK(evaluations == count && search.result().stop == gkca::Stop::exhausted);
    } else {
        CHECK(search.result().stop == gkca::Stop::local_minimum);
        const auto center = grid.at(winner == count ? 0 : winner);
        for (unsigned i = 0; i < count; ++i) {
            const auto s = grid.at(i);
            const int changes = (s.tile_m != center.tile_m) + (s.tile_n != center.tile_n)
                              + (s.unroll != center.unroll);
            CHECK(changes > 1 || seen[i]);
        }
    }
}

} // namespace test

int main() {
    constexpr std::uint32_t m[]{1,2,3,4}, n[]{1,2,3,4,5}, u[]{1,2,3,4,5,6};
    const gkca::Grid grid(m, n, u);
    test::Costs costs{};
    std::uint8_t visited[test::count];
    gkca::Arm arms[4];
    std::mt19937 random(2026);
    for (unsigned seed = 0; seed < 100; ++seed) {
        gkca::Search a(grid, grid.size(), gkca::CoordinateDescent{visited});
        gkca::Search b(grid, grid.size(), gkca::Bandit{arms, seed, 5});
        test::compare(a, grid, costs, false);
        test::compare(b, grid, costs, true);
        for (auto& cost : costs) {
            const auto value = static_cast<gkca::Cost>(random() % 24);
            cost = value < 19 ? std::optional{value} : std::nullopt;
        }
    }
    return 0;
}
