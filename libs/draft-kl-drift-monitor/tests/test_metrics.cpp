#include "draft_kl/metrics.hpp"
#include "test_support.hpp"

#include <array>
#include <numbers>

int main() {
    constexpr std::array point{1.0, 0.0};
    constexpr std::array uniform{0.5, 0.5};
    constexpr std::array opposite{0.0, 1.0};
    const auto same = draft_kl::measure_dense(point, point);
    CHECK(same.valid() && same.top1_match);
    CHECK(same.kl == 0.0 && same.jsd == 0.0);

    const auto forward = draft_kl::measure_dense(point, uniform);
    CHECK(forward.valid() && forward.top1_match);
    CHECK(test::close(forward.kl, std::numbers::ln2));
    CHECK(test::close(forward.jsd, 0.75 * std::log(4.0 / 3.0)));
    const auto reverse = draft_kl::measure_dense(uniform, point);
    CHECK(reverse.valid() && std::isinf(reverse.kl));
    CHECK(test::close(reverse.jsd, forward.jsd));

    const auto disjoint = draft_kl::measure_dense(point, opposite);
    CHECK(disjoint.valid() && !disjoint.top1_match);
    CHECK(std::isinf(disjoint.kl) && disjoint.kl > 0.0);
    CHECK(disjoint.jsd == std::numbers::ln2);

    constexpr std::array a{0.75F, 0.25F, 0.0F};
    constexpr std::array b{0.25F, 0.75F, 0.0F};
    const auto swapped = draft_kl::measure_dense(a, b);
    CHECK(swapped.valid() && !swapped.top1_match);
    CHECK(test::close(swapped.kl, 0.5 * std::log(3.0)));
    CHECK(test::close(swapped.jsd, 0.75 * std::log(1.5) + 0.25 * std::log(0.5)));

    constexpr double d = 0x1p-30;
    constexpr std::array near{0.5 - d, 0.5 + d};
    const auto tiny = draft_kl::measure_dense(near, uniform);
    CHECK(tiny.valid() && !tiny.top1_match);
    CHECK(test::close(tiny.kl, 2.0 * d * d, 1e-30));
    CHECK(test::close(tiny.jsd, 0.5 * d * d, 1e-30));

    constexpr double step = 0x1p-53;
    const auto adjacent = draft_kl::measure_dense(std::array{0.5 + step, 0.5 - step}, uniform);
    CHECK(test::close(adjacent.kl, 2.0 * step * step, 1e-46));
    CHECK(test::close(adjacent.jsd, 0.5 * step * step, 1e-46));

    constexpr double floor = std::numeric_limits<double>::denorm_min();
    const auto extreme = draft_kl::measure_dense(point, std::array{floor, 1.0});
    CHECK(extreme.valid() && std::isfinite(extreme.kl));
    CHECK(test::close(extreme.kl, -std::log(floor)));
    CHECK(test::close(extreme.jsd, std::numbers::ln2));
}
