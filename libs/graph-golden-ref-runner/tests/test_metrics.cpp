#include "test.hpp"

#include <cmath>

int main() {
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    static_assert(gg::ulp_distance(-0.0f, 0.0f) == 0);
    static_assert(gg::ulp_distance(-tiny, tiny) == 2);
    static_assert(gg::ulp_distance(-1.0f, -0x1.000002p0f) == 1);
    static_assert(gg::ulp_distance(1.0f, 0x1.fffffep-1f) == 1);

    const float x[]{1, 4096, 0, -1};
    const float y[]{1, 0x1.000002p12f, 3 * tiny, -0x1.000006p0f};
    const auto strict = gg::compare(x, y);
    CHECK(!strict.passed && strict.first_failure == 1);
    CHECK(strict.max_abs == 0x1p-11 && strict.worst_abs == 1);
    CHECK(strict.max_ulps == 3 && strict.worst_ulps == 2);
    CHECK(gg::compare(x, y, {3, 0x1p-11, 0.999999}).passed);
    CHECK(gg::compare(x, y, {2, 1, -1}).first_failure == 2);
    CHECK(!gg::compare(x, y, {3, 0x1p-12, -1}).passed);

    constexpr auto any = std::numeric_limits<std::uint32_t>::max();
    const float unit[]{1, 0}, diagonal[]{3, 4}, opposite[]{-2, 0};
    const auto cosine = gg::compare(unit, diagonal, {any, 4, 0.6});
    CHECK(cosine.passed && cosine.cosine == 0.6);
    const auto failed = gg::compare(unit, diagonal, {any, 4, std::nextafter(0.6, 1.0)});
    CHECK(!failed.passed && failed.first_failure == gg::npos);
    CHECK(gg::compare(unit, opposite, {any, 3, -1}).cosine == -1);
    return 0;
}
