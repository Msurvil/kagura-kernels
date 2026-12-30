#include "check.hpp"

namespace test {

symshape::Result<symshape::BroadcastPlan> make_plan() {
    const symshape::Dim left[]{symshape::B, symshape::S, 0};
    const symshape::Dim right[]{4, symshape::H, symshape::B - 1};
    return symshape::broadcast(left, right);
}

} // namespace test

int main() {
    using namespace symshape;
    const auto plan = test::make_plan();
    CHECK(plan && plan.value.axes().size() == 3);
    const auto axes = plan.value.axes();
    CHECK(axes[0].guarded() && axes[0].inferred() == Dim{4});
    CHECK(axes[1].guarded() && !axes[1].inferred());
    CHECK(axes[2].guarded() && axes[2].inferred() == Dim{0});
    CHECK(test::matches(plan.value.resolve({1, 5, 5}), {4, 5, 0}));
    CHECK(test::matches(plan.value.resolve({1, 1, 7}), {4, 7, 0}));
    CHECK(test::matches(plan.value.resolve({1, 0, 1}), {4, 0, 0}));
    CHECK(test::matches(plan.value.resolve({1, 1, 0}), {4, 0, 0}));
    CHECK(test::failed(plan.value.resolve({2, 1, 1}), Error::incompatible, 0));
    CHECK(test::failed(plan.value.resolve({1, 0, 3}), Error::incompatible, 1));
    CHECK(test::failed(plan.value.resolve({4, 1, 1}), Error::incompatible, 2));
    CHECK(test::failed(plan.value.resolve({1, 1, -1}), Error::invalid_binding));

    const Dim symbolic[]{S - 2};
    const Dim fixed[]{8};
    const auto constrained = symshape::broadcast(fixed, symbolic);
    CHECK(constrained);
    CHECK(test::failed(constrained.value.resolve({2, 1, 0}), Error::negative_extent, 0));
    CHECK(test::matches(constrained.value.resolve({2, 10, 0}), {8}));
    CHECK(test::matches(constrained.value.resolve({2, 3, 0}), {8}));
    return 0;
}
