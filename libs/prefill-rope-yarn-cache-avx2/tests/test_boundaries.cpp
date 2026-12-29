#include "check.hpp"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
    using Bad = std::invalid_argument;
    using Range = std::out_of_range;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    THROWS(Bad, rope::Cache({0, 10000, 4, 4}));
    THROWS(Bad, rope::Cache({3, 10000, 4, 4}));
    THROWS(Bad, rope::Cache({4, 10000, 0, 4}));
    THROWS(Bad, rope::Cache({4, 10000, 4, 0}));
    for (double theta : {0.0, 1.0, -3.0, inf, nan}) {
        THROWS(Bad, rope::Cache({4, theta, 4, 4}));
    }
    THROWS(Bad, rope::Cache({4, 10000, 4, 4, static_cast<rope::Scaling>(99)}));
    for (auto mode : {rope::Scaling::yarn, rope::Scaling::ntk_by_parts}) {
        for (double fast : {nan, inf, 0.0, 1.0}) {
            THROWS(Bad, rope::Cache({4, 10000, 4, 4, mode, fast, 1}));
        }
        THROWS(Bad, rope::Cache({4, 10000, 4, 4, mode, 32, 0}));
        THROWS(Bad, rope::Cache({4, 10000, 4, 4, mode, 32, nan}));
    }
    THROWS(std::length_error, rope::Cache({limit - 1, 10000, 1, 1}));
    THROWS(std::length_error, rope::Cache({2, 10000, 1, limit}));

    constexpr auto layout = rope::Layout::half_split;
    const rope::Cache cache({4, 10000, 4, 4});
    THROWS(Range, cache.row(4));
    THROWS(Range, cache.row(limit));
    const std::span<float> empty;
    rope::rotate_inplace(cache, {0, 1, layout, 4}, empty);
    THROWS(Bad, rope::rotate_inplace(cache, {0, 0}, empty));
    THROWS(Bad, rope::rotate_inplace(cache, {2, limit}, empty));
    THROWS(Bad, rope::rotate_inplace(cache, {limit, 2}, empty));
    THROWS(Bad, rope::rotate_inplace(cache, {1, 1}, empty));
    THROWS(Range, rope::rotate_inplace(cache, {0, 1, layout, limit}, empty));

    const auto input = test::inputs(12);
    auto dst = input;
    const std::array<std::size_t, 3> bad_ids{3, 0, 4};
    const std::array<std::size_t, 2> short_ids{1, 2};
    THROWS(Range, rope::rotate(cache, {3, 1, layout, 0, bad_ids}, input, dst));
    THROWS(Range, rope::rotate_inplace(cache, {3, 1, layout, 2}, dst));
    THROWS(Range, rope::rotate_inplace(cache, {3, 1, layout, limit}, dst));
    THROWS(Bad, rope::rotate_inplace(cache, {3, 1, layout, 0, short_ids}, dst));
    THROWS(Bad, rope::rotate_inplace(cache, {3, 1, layout, 1, bad_ids}, dst));
    THROWS(Bad, rope::rotate_inplace(cache, {3, 1, static_cast<rope::Layout>(-1)}, dst));
    THROWS(Bad, rope::rotate_inplace(cache, {3, 1}, dst, static_cast<rope::Backend>(-1)));
    THROWS(Bad, rope::rotate(cache, {3, 1}, input, std::span(dst).first(11)));
    THROWS(Bad, rope::rotate(cache, {3, 1}, std::span(input).first(11), dst));
    THROWS(Bad, rope::rotate(cache, {2, 1}, std::span(dst).first(8), std::span(dst).last(8)));
    THROWS(Bad, rope::rotate(cache, {2, 1}, std::span(dst).last(8), std::span(dst).first(8)));
    if (!rope::avx2_available()) {
        THROWS(std::runtime_error, rope::rotate_inplace(cache, {3, 1}, dst, rope::Backend::avx2));
    }
    CHECK(input == dst);
}
