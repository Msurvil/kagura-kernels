#include "test.hpp"

#include <algorithm>
#include <array>
#include <vector>

using namespace parity;
static_assert(ulp_distance(-0.f, 0.f) == 0);
static_assert(ulp_distance(-1.f, -1.f - 0x1p-23f) == 1);

int main() {
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(ulp_distance(-tiny, tiny) == 2);
    CHECK(ulp_distance(std::numeric_limits<float>::max(), inf) == 1);
    CHECK(ulp_distance(-inf, inf) == 0xff000000u);
    CHECK(ulp_distance(nan, nan) == 0xffffffffu);

    auto m = evaluate(std::array{3., 4.}, std::array{0.f, 5.f}, 7);
    CHECK(test::close(m.cosine, .8));
    CHECK(test::close(m.l2_relative_error, std::sqrt(10.) / 5));
    CHECK(m.max_abs_err == 3. && m.p99_relative_error == 1.);
    CHECK(m.top_k == 2 && m.top_k_overlap == 1 && m.kendall_tau == 1);

    std::array<float, 2> zero{};
    m = evaluate(zero, zero);
    CHECK(m.cosine == 1 && m.l2_relative_error == 0 && m.p99_relative_error == 0);
    m = evaluate(zero, std::array{0.f, 1.f});
    CHECK(m.cosine == 0 && std::isinf(m.l2_relative_error) && std::isinf(m.p99_relative_error));
    m = evaluate(std::array{1., 1.}, std::array{-1.f, -1.f});
    CHECK(m.cosine == -1 && m.l2_relative_error == 2);
    m = evaluate(std::array{1.e300, -1.e300}, std::array{1.f, -1.f});
    CHECK(m.cosine == 1 && m.l2_relative_error == 1);
    m = evaluate(std::array{1. + 0x1p-40}, std::array{1.f});
    CHECK(m.max_ulp == 0 && m.max_abs_err == 0x1p-40);
    const auto largest = std::numeric_limits<float>::max();
    m = evaluate(std::array{0x1.ffffffp127}, std::array{largest});
    CHECK(m.max_ulp == 1);
    m = evaluate(std::array{-0x1.fffffe8p127}, std::array{-largest});
    CHECK(m.max_ulp == 0);
    m = evaluate(std::array{1.f}, std::array{1.f + 0x1p-23f});
    CHECK(m.max_ulp == 1);

    const std::array ref{5.f, 4.f, 3.f, 2.f, 1.f};
    m = evaluate(ref, std::array{3.f, 4.f, 5.f, 2.f, 1.f}, 3);
    CHECK(m.top_k_overlap == 1 && m.kendall_tau == -1);
    m = evaluate(ref, std::array{4.f, 5.f, 1.f, 2.f, 3.f}, 3);
    CHECK(m.common_top_k == 2 && m.top_k_overlap == 2. / 3 && m.kendall_tau == -1);
    m = evaluate(ref, std::array{4.f, 5.f, 3.f, 2.f, 1.f}, 3);
    CHECK(test::close(m.kendall_tau, 1. / 3));
    m = evaluate(ref, std::array{1.f, 1.f, 1.f, 1.f, 1.f}, 2);
    CHECK(m.top_k_overlap == 1 && m.kendall_tau == 1);
    std::vector<float> a(100, 1), b(100);
    for (unsigned i = 0; i < 100; ++i) b[i] = static_cast<float>(i + 1);
    m = evaluate(a, b);
    CHECK(m.p99_relative_error == 98 && m.max_abs_err == 99);
    CHECK(m.top_k_overlap == 0);
    m = evaluate(std::array{nan, inf, 1.f, -inf}, std::array{nan, 1.f, 1.f, inf});
    CHECK(m.nan_count == 2 && m.inf_count == 3 && m.finite_pairs == 1);
    CHECK(m.cosine == 1 && m.top_k == 1);
    CHECK(evaluate(std::span<const float>{}, {}).finite_pairs == 0);
    CHECK(test::rejects([&] { evaluate(a, b, 0); }));
    CHECK(test::rejects([&] { evaluate(a, zero); }));
}
