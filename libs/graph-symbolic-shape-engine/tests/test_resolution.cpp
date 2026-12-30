#include "check.hpp"

int main() {
    using namespace symshape;
    const Bindings values{3, 7, 8};
    const Dim expr = B + 2 * S - H - 4;
    const auto extent = expr.resolve(values);
    CHECK(extent && extent.value == 5);
    CHECK(test::failed(expr.resolve({2, 0, 1}), Error::negative_extent));
    CHECK(test::failed(Dim{-1}.resolve(values), Error::negative_extent));
    CHECK(test::failed(H.resolve({-1, 0, 1}), Error::invalid_binding));

    const Dim input[]{B, 2 * S + 1, H - B, 4};
    const auto shape = symshape::resolve(input, values);
    CHECK(test::matches(shape, {3, 15, 5, 4}));
    const auto count = shape.value.elements();
    CHECK(count && count.value == 900);
    CHECK(test::matches(symshape::resolve(input, {2, 0, 2}), {2, 1, 0, 4}));
    const auto bad = symshape::resolve(input, {3, 2, 1});
    CHECK(test::failed(bad, Error::negative_extent, 2));
    CHECK(bad.value.extents().empty());
    CHECK(test::failed(symshape::resolve(input, {1, -1, 1}), Error::invalid_binding));

    const auto scalar = symshape::resolve({}, values);
    CHECK(test::matches(scalar, {}));
    const auto scalar_count = scalar.value.elements();
    CHECK(scalar_count && scalar_count.value == 1);
    return 0;
}
