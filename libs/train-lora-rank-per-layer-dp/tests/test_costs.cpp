#include "check.hpp"
#include "rank_dp/allocator.hpp"

#include <limits>

using namespace rank_dp;

int main() {
    const Module a{"layer.0.q", 4096, 1024, {96, 32, 16, 8, 4, 2}, 12};
    const Module b{"layer.0.v", 4096, 4096, {40, 20, 10, 5, 2, 1}};
    for (const auto rank : ranks) {
        CHECK(cost(a, rank).parameters == 5120ull * rank);
        CHECK(cost(a, rank).bytes == 61440ull * rank);
        CHECK(cost(b, rank).bytes == 16384ull * rank);
    }
    Allocator solver({a, b});
    Allocation out;
    for (const auto unit : {Unit::parameters, Unit::bytes}) {
        const auto step = unit == Unit::parameters ? 13312ull : 77824ull;
        for (std::size_t k = 1; k < ranks.size(); ++k) {
            solver.uniform({unit, step * ranks[k] - 1}, out);
            CHECK(out.ranks == std::vector<Rank>(2, ranks[k - 1]));
            solver.uniform({unit, step * ranks[k]}, out);
            CHECK(out.ranks == std::vector<Rank>(2, ranks[k]));
            CHECK(out.error == a.errors[k] + b.errors[k]);
            CHECK(out.cost.parameters == 13312ull * ranks[k]);
            CHECK(out.cost.bytes == 77824ull * ranks[k]);
        }
        solver.exact({unit, 0}, out);
        CHECK(out.ranks == std::vector<Rank>(2, 0));
        CHECK(out.cost == Cost{});
        CHECK(out.error == 136);
        solver.exact({unit, std::numeric_limits<std::uint64_t>::max()}, out);
        CHECK(out.ranks == std::vector<Rank>(2, 64));
        CHECK(out.error == 3);
    }
    // Exercise a capacity well above the 32-bit range, including its remainder.
    const Module wide{"wide", 1ull << 32, 1ull << 32, a.errors, 16};
    Allocator large({wide});
    large.exact({Unit::bytes, (1ull << 40) - 1}, out);
    CHECK(out.ranks[0] == 4);
    CHECK(out.cost.bytes == 1ull << 39);
    large.exact({Unit::bytes, 1ull << 40}, out);
    CHECK(out.ranks[0] == 8);
}
