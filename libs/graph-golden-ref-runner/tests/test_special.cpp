#include "test.hpp"

#include <cmath>

int main() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float huge = std::numeric_limits<float>::max();
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    constexpr gg::Tolerance loose{0xffffffffu, inf, -1};
    const float zeros[]{0, -0.0f}, swapped[]{-0.0f, 0}, subnormal[]{tiny, 0};
    CHECK(gg::compare(zeros, swapped).passed);
    CHECK(gg::compare(zeros, subnormal, loose).cosine == 0);
    CHECK(gg::compare(subnormal, zeros, loose).cosine == 0);
    const float orthogonal[]{0, tiny}, negative[]{-tiny, 0};
    CHECK(gg::compare(subnormal, orthogonal, loose).cosine == 0);
    CHECK(gg::compare(subnormal, negative, loose).cosine == -1);

    const float extremes[]{huge, 1, -huge}, reverse[]{-huge, -1, huge}, ones[]{1, 1, 1};
    const auto r = gg::compare(extremes, reverse, loose);
    CHECK(r.passed && r.cosine == -1 && r.max_abs == 2.0 * huge);
    CHECK(r.max_ulps == 0xfefffffeu && gg::compare(extremes, ones, loose).cosine > 0);
    for (float bad : {inf, -inf, nan}) {
        const float invalid[]{0, bad};
        const auto match = gg::compare(invalid, invalid, loose);
        CHECK(!match.passed && match.first_nonfinite == 1 && std::isnan(match.cosine));
        CHECK(gg::compare(zeros, invalid, loose).first_failure == 1);
        CHECK(!gg::compare(invalid, zeros, loose).passed);
    }
    THROWS_AS(std::invalid_argument, gg::compare(zeros, zeros, {0, nan, 0}));
    THROWS_AS(std::invalid_argument, gg::compare(zeros, zeros, {0, -1, 0}));
    THROWS_AS(std::invalid_argument, gg::compare(zeros, zeros, {0, 0, nan}));
    THROWS_AS(std::invalid_argument, gg::compare(zeros, zeros, {0, 0, -1.01}));
    THROWS_AS(std::invalid_argument, gg::compare(zeros, zeros, {0, 0, 1.01}));
    return 0;
}
