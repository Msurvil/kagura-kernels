#include "check.hpp"

#include <limits>

int main() {
    using namespace symshape;
    const Dim even[]{2 * B};
    const Dim odd[]{2 * S + 3};
    CHECK(test::failed(symshape::broadcast(even, odd), Error::incompatible, 0));
    const Dim above[]{2 * B + S + 2};
    CHECK(test::failed(symshape::broadcast(above, even), Error::incompatible, 0));
    CHECK(test::failed(symshape::broadcast(even, above), Error::incompatible, 0));

    const Dim any[]{H};
    const auto check = symshape::broadcast(any, even);
    CHECK(check && check.value.axes()[0].rule == BroadcastRule::check);
    CHECK(check.value.axes()[0].inferred() == even[0]);
    CHECK(test::matches(check.value.resolve({3, 0, 1}), {6}));
    CHECK(test::matches(check.value.resolve({3, 0, 6}), {6}));
    CHECK(test::failed(check.value.resolve({3, 0, 3}), Error::incompatible, 0));

    const Dim descending[]{8 - 2 * S};
    const auto meet = symshape::broadcast(even, descending);
    CHECK(meet && test::matches(meet.value.resolve({3, 1, 0}), {6}));
    CHECK(test::failed(meet.value.resolve({4, 5, 0}), Error::negative_extent, 0));
    const Dim singleton[]{2 * S + 1};
    const auto unit = symshape::broadcast(even, singleton);
    CHECK(unit && test::matches(unit.value.resolve({0, 0, 0}), {0}));

    // Both coefficient and offset gaps span the entire unsigned range.
    constexpr auto lo = (std::numeric_limits<Int>::min)();
    constexpr auto hi = (std::numeric_limits<Int>::max)();
    const Dim up[]{Dim{hi, 28, 0, lo}};
    const Dim down[]{Dim{lo, 28, 0, hi}};
    const auto extreme = symshape::broadcast(up, down);
    CHECK(extreme && extreme.value.axes()[0].rule == BroadcastRule::check);
    CHECK(test::matches(extreme.value.resolve({1, 1, 0}), {27}));
    CHECK(test::failed(extreme.value.resolve({1, 0, 0}), Error::negative_extent, 0));
    return 0;
}
