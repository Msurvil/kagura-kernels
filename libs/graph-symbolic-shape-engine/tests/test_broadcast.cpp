#include "check.hpp"

int main() {
    using namespace symshape;
    const Dim feature[]{B, S + 1 + S, 1, H};
    const Dim bias[]{2 * S + 1, 4, 1};
    const auto plan = symshape::broadcast(feature, bias);
    CHECK(plan);
    const auto axes = plan.value.axes();
    CHECK(axes.size() == 4);
    const Dim expected[]{B, 2 * S + 1, 4, H};
    for (std::size_t i = 0; i < axes.size(); ++i) {
        CHECK(!axes[i].guarded());
        CHECK(axes[i].inferred() == expected[i]);
    }
    const Bindings values{3, 4, 32};
    CHECK(test::matches(plan.value.resolve(values), {3, 9, 4, 32}));
    const auto reverse = symshape::broadcast(bias, feature);
    CHECK(reverse && test::matches(reverse.value.resolve(values), {3, 9, 4, 32}));
    const auto scalar = symshape::broadcast({}, {});
    CHECK(scalar && test::matches(scalar.value.resolve(values), {}));
    const auto identity = symshape::broadcast({}, feature);
    CHECK(identity && test::matches(identity.value.resolve(values), {3, 9, 1, 32}));

    const Dim empty[]{0, 1, 0};
    const Dim units[]{1, 0, 0};
    const auto zero = symshape::broadcast(empty, units);
    CHECK(zero && test::matches(zero.value.resolve(values), {0, 0, 0}));
    const Dim conflict[]{1, 2};
    CHECK(test::failed(symshape::broadcast(empty, conflict), Error::incompatible, 2));
    const Dim negative[]{S, -2};
    CHECK(test::failed(symshape::broadcast(feature, negative), Error::negative_extent, 3));
    const Dim invalid[]{B * S};
    CHECK(test::failed(symshape::broadcast(invalid, bias), Error::non_affine, 2));
    return 0;
}
