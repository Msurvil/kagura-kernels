#include "check.hpp"

#include <limits>

int main() {
    using namespace symshape;
    std::array<Dim, max_rank + 1> input{};
    input.fill(H);
    const ShapeView full{input.data(), max_rank};
    const Bindings values{0, 0, 2};
    const auto plan = symshape::broadcast(full, {});
    CHECK(plan && plan.value.axes().size() == max_rank);
    const auto resolved = plan.value.resolve(values);
    CHECK(resolved && resolved.value.extents().size() == max_rank);
    CHECK(resolved.value.extents().back() == 2);
    CHECK(test::failed(symshape::resolve(input, values), Error::rank_limit));
    CHECK(test::failed(symshape::broadcast(input, full), Error::rank_limit));
    CHECK(test::failed(symshape::broadcast({}, input), Error::rank_limit));
    CHECK(test::failed(symshape::resolve({}, {-1, 0, 0}), Error::invalid_binding));

    constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
    const Dim factors[]{4294967295LL, 4294967297LL, 2, 0};
    const ShapeView all{factors};
    const auto exact = symshape::resolve(all.first(2), values);
    CHECK(exact);
    const auto largest = exact.value.elements();
    CHECK(largest && largest.value == limit);
    const auto oversized = symshape::resolve(all.first(3), values);
    CHECK(oversized && test::failed(oversized.value.elements(), Error::overflow, 2));
    const auto empty = symshape::resolve(all, values);
    CHECK(empty);
    const auto count = empty.value.elements();
    CHECK(count && count.value == 0);
    return 0;
}
