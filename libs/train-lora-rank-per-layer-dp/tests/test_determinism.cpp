#include "check.hpp"
#include "rank_dp/allocator.hpp"

using namespace rank_dp;

int main() {
    const Errors e{10, 6, 2, 0, 0, 0};
    const Budget budget{Unit::parameters, 24};
    Allocator solver({{"x", 1, 1, e}, {"y", 1, 1, e}, {"z", 1, 1, e}});
    Allocation first, other;
    solver.exact(budget, first);
    CHECK(first.ranks == std::vector<Rank>({8, 4, 0}));
    CHECK(first.error == 18);
    for (std::uint64_t n = 0; n < 100; ++n) {
        solver.exact({Unit::bytes, n * 7}, other);
        solver.exact(budget, other);
        CHECK(other == first);
        solver.greedy(budget, other);
        CHECK(other == first);
        solver.exact({Unit::bytes, budget.limit * 2 + 1}, other);
        CHECK(other == first);
    }
    Allocator different({{"a", 4, 2, e}, {"b", 2, 2, e}});
    different.exact({Unit::parameters, 25}, other);
    CHECK(other.ranks == std::vector<Rank>({0, 4}));
    CHECK(other.cost.parameters == 16);

    Allocator flat({{"a", 5, 2, {1, 1, 1, 1, 1, 1}}, {"b", 2, 2, e}});
    flat.exact({Unit::bytes, 2000}, other);
    CHECK(other.ranks == std::vector<Rank>({0, 16}));
    flat.uniform({Unit::bytes, 2000}, other);
    CHECK(other.ranks == std::vector<Rank>({16, 16}));
}
