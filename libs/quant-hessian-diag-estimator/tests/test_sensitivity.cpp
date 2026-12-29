#include "check.hpp"
#include "qhess/sensitivity.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>

namespace test {

// Independent oracle enumerating all reconstruction points on the signed grid.
double minimum_error(double weight, double scale, int bits) {
    const int intervals = (1 << bits) - 1;
    double best = std::numeric_limits<double>::infinity();
    for (int k = 0; k <= intervals; ++k) {
        const double point = -scale + 2 * scale * k / intervals;
        best = std::min(best, (weight - point) * (weight - point));
    }
    return best;
}

} // namespace test

int main() {
    static_assert(qhess::bitwidths == std::array{1.5, 2.0, 4.0, 8.0});
    std::array weights{3.0, -1.0, 0.0, 1.0};
    std::array h{4.0, 2.0, 0.0, 1.0};
    const auto exact = qhess::estimate_sensitivity(weights, h);
    test::check(exact.error == qhess::ErrorCurve{6, 0, 0, 0});
    test::check(exact.sensitivity_score() == 6);
    test::check(exact.delta_error_per_byte() == qhess::ErrorCurve{0, 24, 0, 0});

    constexpr double largest = std::numeric_limits<double>::max();
    const auto mixed = qhess::estimate_sensitivity(std::array{0.0, 1.25}, std::array{largest, 0.0});
    test::near(mixed.error[0] / largest, 1.25 * 1.25 * 5.0 / 9.0, 1e-15);

    std::array<double, 513> w{}, diagonal{};
    std::array<qhess::ErrorCurve, w.size()> terms{};
    std::mt19937_64 rng(77);
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] = (static_cast<double>(rng() % 20001) - 10000.0) / 4096;
        diagonal[i] = static_cast<double>(rng() % 32) / 4;
    }
    constexpr std::size_t group = 31;
    std::fill_n(w.begin(), group, 0.0);
    const auto total = qhess::estimate_sensitivity(w, diagonal, terms, group);
    test::check(total.error == qhess::estimate_sensitivity(w, diagonal, {}, group).error);
    test::check(total.weight_count == w.size());
    qhess::ErrorCurve accumulated{};
    for (std::size_t i = 0; i < w.size(); ++i) {
        const auto start = i / group * group;
        double scale = 0;
        for (auto j = start; j < std::min(w.size(), start + group); ++j) {
            scale = std::max(scale, std::abs(w[j]));
        }
        const double e1 = test::minimum_error(w[i], scale, 1);
        const double e2 = test::minimum_error(w[i], scale, 2);
        const qhess::ErrorCurve reference{0.5 * (e1 + e2), e2,
                                          test::minimum_error(w[i], scale, 4),
                                          test::minimum_error(w[i], scale, 8)};
        for (std::size_t b = 0; b < reference.size(); ++b) {
            test::near(terms[i][b], reference[b] * diagonal[i], 2e-14);
            test::check(terms[i][b] >= 0);
            if (b) {
                test::check(terms[i][b] <= terms[i][b - 1]);
            }
            accumulated[b] += terms[i][b];
        }
    }
    test::check(accumulated == total.error);
    for (std::size_t b = 1; b < accumulated.size(); ++b) {
        test::check(accumulated[b] < accumulated[b - 1]);
    }
    test::check(qhess::estimate_sensitivity(w, diagonal, {}, 1).error == qhess::ErrorCurve{});
    const auto all = qhess::estimate_sensitivity(w, diagonal);
    const auto oversize = qhess::estimate_sensitivity(w, diagonal, {}, std::numeric_limits<std::size_t>::max());
    test::check(all.error == oversize.error);
}
