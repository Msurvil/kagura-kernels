#include "check.hpp"
#include "spec_sim/model.hpp"

#include <algorithm>
#include <limits>

int main() {
    const spec_sim::Tree tree{2, 3, 1, 2};
    CHECK(tree.depth() == 4);
    CHECK(tree.width() == 12);
    CHECK(tree.positions() == 27);
    CHECK(spec_sim::Tree{}.positions() == 1);
    CHECK(spec_sim::Tree{}.depth() == 0);
    CHECK(spec_sim::Tree{1, 1, 1, 1, 1, 1, 1, 1}.positions() == 9);
    const auto grid = spec_sim::enumerate_trees({3, 2, 3, 6});
    const std::vector<spec_sim::Tree> expected{
        {1}, {1, 1}, {1, 1, 1}, {1, 1, 2}, {1, 2}, {1, 2, 1}, {2}, {2, 1}
    };
    CHECK(grid.size() == expected.size());
    for (const auto& shape : expected) {
        CHECK(std::ranges::count(grid, shape) == 1);
    }
    CHECK(spec_sim::enumerate_trees({0}).empty());
    CHECK(spec_sim::enumerate_trees({8, 3, 1, 9}).size() == 8);
    CHECK(spec_sim::enumerate_trees({8, 3, 5, 1}).empty());
    CHECK(check::throws([] { (void)spec_sim::enumerate_trees({9}); }));
    CHECK(check::throws([] { (void)spec_sim::enumerate_trees({3, 0}); }));
    CHECK(check::throws([] { (void)spec_sim::Tree{1, 0}; }));
    CHECK(check::throws([] { (void)spec_sim::Tree{1, 1, 1, 1, 1, 1, 1, 1, 1}; }));
    CHECK(check::throws([] { (void)spec_sim::Tree{65536, 65536}; }));
    constexpr unsigned limit = std::numeric_limits<unsigned>::max();
    CHECK(spec_sim::Tree{limit - 1}.positions() == limit);
    CHECK(check::throws([] { (void)spec_sim::Tree{limit}; }));
}
