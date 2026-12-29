#include "check.hpp"
#include "rank_dp/allocator.hpp"

#include <limits>
#include <stdexcept>

using namespace rank_dp;

int main() {
    const Budget unlimited{Unit::bytes, std::numeric_limits<std::uint64_t>::max()};
    Allocation result{{4}, {1, 2}, 3};
    Allocator empty({});
    empty.prepare_exact(unlimited);
    empty.exact(unlimited, result);
    CHECK(result == Allocation{});
    empty.greedy(unlimited, result);
    CHECK(result == Allocation{});
    empty.uniform(unlimited, result);
    CHECK(result == Allocation{});

    Module m{"m", 2, 2, {20, 10, 5, 4, 3, 2}};
    Allocator solver({m});
    solver.exact({Unit::bytes, 31}, result);
    CHECK(result.error == 20 && result.cost == Cost{});
    solver.exact({Unit::bytes, 32}, result);
    CHECK(result.error == 10 && result.cost.bytes == 32);

    // The unaffordable module must not cause a grid with trillions of cells.
    Allocator sparse({m, {"huge", 1ull << 53, 1, m.errors}});
    sparse.prepare_exact({Unit::parameters, 1ull << 52});
    sparse.exact({Unit::parameters, 1ull << 52}, result);
    CHECK(result.ranks == std::vector<Rank>({64, 0}));
    CHECK(result.cost.parameters == 256);

    // Beyond double's integer precision, missing the second upgrade by a
    // single unit must still keep it out. A flat module contributes no steps.
    Module huge{"huge", 1ull << 51, 1ull << 51, m.errors};
    Allocator precise({huge, huge, {"flat", 1, 2, {}}});
    precise.exact({Unit::parameters, (1ull << 55) - 1}, result);
    CHECK(result.ranks == std::vector<Rank>({4, 0, 0}));
    precise.exact({Unit::parameters, 1ull << 55}, result);
    CHECK(result.ranks == std::vector<Rank>({4, 4, 0}));

    CHECK(test::throws<std::invalid_argument>([&] { (void)cost(m, 1); }));
    CHECK(test::throws<std::invalid_argument>([&] {
        solver.exact({static_cast<Unit>(42), 10}, result);
    }));

    const auto invalid = [](Module bad) {
        CHECK(test::throws<std::invalid_argument>([&] { Allocator rejected({bad}); }));
    };
    invalid({"m", 0, 1, {}});
    invalid({"m", 1, 0, {}});
    invalid({"m", 1, 1, {}, 0});
    for (double x : {-1.0, 12.0, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
        auto bad = m;
        bad.errors[2] = x;
        invalid(bad);
    }
    const auto max = unlimited.limit;
    CHECK(test::throws<std::overflow_error>([&] { Allocator rejected({{"m", max, 1, {}}}); }));
    CHECK(test::throws<std::overflow_error>([&] {
        Allocator rejected({{"m", 2, 2, {}, max / 2}});
    }));
    m.in_dim = max / 64;
    CHECK(test::throws<std::overflow_error>([&] { (void)cost(m, 64); }));
    m.in_dim = max / 192;
    CHECK(test::throws<std::overflow_error>([&] { Allocator rejected({m, m}); }));
    m.in_dim = 1;
    m.errors[0] = std::numeric_limits<double>::max();
    CHECK(test::throws<std::overflow_error>([&] { Allocator rejected({m, m}); }));
}
