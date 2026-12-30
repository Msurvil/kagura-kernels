#include "check.hpp"
#include "gkca/search.hpp"

int main() {
    constexpr std::uint32_t axis[]{1, 2, 3}, columns[]{8, 16};
    const gkca::Grid grid(axis, columns, axis);
    constexpr gkca::Cost costs[]{40, 15, 35};
    constexpr std::uint32_t greedy[]{4,16,6,11,10,9,8,7,17,12,13,14,15,3,2,1,0,5};
    constexpr std::uint32_t exploring[]{4,16,6,11,17,3,10,12,2,9,8,13,1,7,14,0,15,5};
    gkca::Arm arms[3];
    for (const auto scale : {0u, 100u}) {
        gkca::Search search(grid, 99, gkca::Bandit{arms, 42, scale});
        for (std::uint32_t i = 0; i < grid.size(); ++i) {
            const auto next = search.next();
            CHECK(next == grid.at(scale == 0 ? greedy[i] : exploring[i]));
            CHECK(search.observe(costs[next->tile_m - 1]));
        }
        const auto result = search.result();
        CHECK(!search.next() && result.stop == gkca::Stop::exhausted);
        CHECK(result.best && result.best->schedule == grid.at(6));
        CHECK(result.best->cost == 15 && result.best->evaluation == 3);
    }
    // An infeasible row receives the maximum penalty but can never win.
    gkca::Search search(grid, 4, gkca::Bandit{arms, 42, 0});
    CHECK(search.observe(std::nullopt));
    CHECK(search.observe(20));
    CHECK(search.observe(50));
    CHECK(search.next() == grid.at(17));
    CHECK(search.observe(0));
    CHECK(search.result().stop == gkca::Stop::budget);
    CHECK(search.result().best && search.result().best->cost == 0);
    return 0;
}
