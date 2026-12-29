#include "test.hpp"

#include <algorithm>
#include <array>
#include <vector>

using namespace parity;
int main() {
    const float hi = std::numeric_limits<float>::max();
    const float lo = std::numeric_limits<float>::denorm_min();
    CHECK(gold_dot({}, {}) == 0);
    CHECK(gold_dot(std::array{hi, lo, -hi}, std::array{hi, lo, hi}) == 0x1p-298);
    CHECK(gold_dot(std::array{hi, -lo, -hi}, std::array{hi, lo, hi}) == -0x1p-298);
    CHECK(gold_dot(std::array{1.f, 0x1p-53f}, std::array{1.f, 1.f}) == 1.);
    CHECK(gold_dot(std::array{1.f, 0x1p-53f, lo}, std::array{1.f, 1.f, lo}) == 1. + 0x1p-52);
    CHECK(gold_dot(std::array{1.f, 3 * 0x1p-53f}, std::array{1.f, 1.f}) == 1. + 0x1p-51);
    CHECK(gold_dot(std::array{1.f, -0x1p-54f, -lo}, std::array{1.f, 1.f, lo}) == 1. - 0x1p-53);
    CHECK(gold_dot(std::array{hi}, std::array{hi}) == static_cast<double>(hi) * hi);

    std::vector<float> a(8192, hi), b(8192, hi);
    CHECK(gold_dot(a, b) == std::ldexp(static_cast<double>(hi) * hi, 13));
    std::fill(a.begin(), a.begin() + 4096, -hi);
    a.push_back(lo);
    b.push_back(lo);
    CHECK(gold_dot(a, b) == 0x1p-298);
    for (int e = -149; e <= 127; ++e) {
        const float p = std::ldexp(1.f, e);
        const double exact = std::ldexp(1., 2 * e);
        CHECK(gold_dot(std::array{p, hi, -hi}, std::array{p, hi, hi}) == exact);
    }
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(std::isnan(gold_dot(std::array{inf, -inf}, std::array{1.f, 1.f})));
    CHECK(std::isnan(gold_dot(std::array{inf}, std::array{0.f})));
    CHECK(gold_dot(std::array{inf}, std::array{-1.f}) == -inf);
    CHECK(test::rejects([&] { gold_dot(a, {}); }));
    std::array<double, 2> out{};
    gold_gemv(std::array{1.f, 2.f, -3.f, 4.f}, std::array{2.f, -1.f}, out);
    CHECK(out[0] == 0 && out[1] == -10);
    CHECK(test::rejects([&] { gold_gemv(a, b, out); }));
}
