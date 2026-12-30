#include "check.hpp"

#include <limits>

int main() {
    using namespace symshape;
    constexpr auto lo = (std::numeric_limits<Int>::min)();
    constexpr auto hi = (std::numeric_limits<Int>::max)();
    CHECK((Dim{hi} + 1).error() == Error::overflow);
    CHECK((Dim{lo} + -1).error() == Error::overflow);
    CHECK((lo * H - H).error() == Error::overflow);
    CHECK((Dim{0} - lo).error() == Error::overflow);
    CHECK(Dim{lo} - lo == 0);
    CHECK((-Dim{lo}).error() == Error::overflow);
    CHECK((Dim{lo} / -1).error() == Error::overflow);
    CHECK(Dim{lo} / lo == 1);
    CHECK(Dim{lo} * 1 == lo);
    CHECK((Dim{lo} * -1).error() == Error::overflow);
    CHECK((hi * S * 2).error() == Error::overflow);
    CHECK((lo * B * lo).error() == Error::overflow);
    CHECK((Dim{lo / 2} * 2) == lo);

    const Bindings large{hi, hi, hi};
    CHECK(test::failed((B + 1).resolve(large), Error::overflow));
    CHECK(test::failed((lo * S).resolve(large), Error::negative_extent));
    CHECK(test::failed(Dim{hi, hi, hi, hi}.resolve(large), Error::overflow));
    CHECK(test::failed(Dim{lo, lo, lo, lo}.resolve(large), Error::negative_extent));
    const auto cancelled = Dim{hi, -hi, 1, 0}.resolve(large);
    CHECK(cancelled && cancelled.value == hi);
    const auto exact = Dim{lo, hi, 1, 11}.resolve(large);
    CHECK(exact && exact.value == 11);
    const auto borrow = Dim{1LL << 32, -1, 0, 0}.resolve({1LL << 32, hi, 0});
    CHECK(test::failed(borrow, Error::overflow));
    const auto across = Dim{1LL << 32, -1, 0, -2}.resolve({1LL << 32, hi, 0});
    CHECK(across && across.value == hi);

    const Dim input[]{H, B + 1};
    const Dim other[]{1};
    const auto plan = symshape::broadcast(input, other);
    CHECK(plan && test::failed(plan.value.resolve(large), Error::overflow, 1));
    CHECK(test::failed(symshape::resolve(input, large), Error::overflow, 1));
    return 0;
}
