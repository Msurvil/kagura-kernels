#include "check.hpp"
#include "rank_dp/spectrum.hpp"

#include <limits>
#include <stdexcept>

using namespace rank_dp;

namespace {

void compare(const Errors& got, const Errors& expected, double tolerance = 1e-10) {
    for (std::size_t k = 0; k < ranks.size(); ++k) {
        CHECK(test::close(got[k], expected[k], tolerance));
    }
}

// Orthogonal rotations preserve the planted singular values.
std::vector<double> rotated(std::size_t m, std::size_t n, std::span<const double> values) {
    std::vector<double> a(m * n);
    for (std::size_t i = 0; i < values.size(); ++i) {
        a[i * n + i] = values[i];
    }
    const auto rotate = [](double& x, double& y) {
        const auto old = x;
        x = 0.6 * x - 0.8 * y;
        y = 0.8 * old + 0.6 * y;
    };
    for (std::size_t j = 1; j < n; ++j) {
        for (std::size_t i = 0; i < m; ++i) {
            rotate(a[i * n + j - 1], a[i * n + j]);
        }
    }
    for (std::size_t i = 1; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            rotate(a[(i - 1) * n + j], a[i * n + j]);
        }
    }
    return a;
}

} // namespace

int main() {
    const std::array values{5., 4., 3., 2., 1.};
    const Errors expected{110, 2, 0, 0, 0, 0};
    compare(tail_errors(values, 2), expected);
    compare(tail_errors({}), {});
    CHECK(tail_errors(std::array{1e12, 4., 3., 2., 1.})[1] == 1);
    const auto wide = rotated(5, 9, values);
    compare(exact_svd_errors(wide, 5, 9, 2), expected);
    compare(randomized_svd_errors(wide, 5, 9, {}, 2), expected);
    compare(exact_svd_errors(std::vector<double>(12), 3, 4), {});
    compare(exact_svd_errors(std::array{1e150, -1e150}, 2, 1, 1e-300),
            Errors{2, 0, 0, 0, 0, 0});

    constexpr std::size_t m = 93, n = 80;
    std::vector<double> spectrum(n, 1);
    std::vector<double> identity(m * n);
    for (std::size_t i = 0; i < n; ++i) {
        identity[i * n + i] = 1;
    }
    // A 64-column sketch must still report all 16 missing unit singular values.
    const auto flat = randomized_svd_errors(identity, m, n, {37, 0, 1});
    compare(flat, Errors{80, 76, 72, 64, 48, 16});
    for (std::size_t i = 0; i < n; ++i) {
        spectrum[i] = 1 / (1 + static_cast<double>(i) * 0.2);
    }
    const auto dense = rotated(m, n, spectrum);
    const auto exact = exact_svd_errors(dense, m, n);
    compare(exact, tail_errors(spectrum));
    const RandomizedSvd options{827, 8, 2};
    const auto estimate = randomized_svd_errors(dense, m, n, options);
    CHECK(estimate == randomized_svd_errors(dense, m, n, options));
    CHECK(test::close(estimate[0], exact[0]));
    for (std::size_t k = 1; k < ranks.size(); ++k) {
        CHECK(estimate[k] + 1e-10 >= exact[k]);
        CHECK(estimate[k] <= 1.05 * exact[k]);
    }
    const auto low_rank = rotated(m, n, values);
    compare(randomized_svd_errors(low_rank, m, n, options, 2), expected);
    compare(exact_svd_errors(low_rank, m, n, 2), expected);

    CHECK(test::throws<std::invalid_argument>([] { (void)tail_errors(std::array{1., 2.}); }));
    CHECK(test::throws<std::invalid_argument>([] { (void)tail_errors(std::array{-1.}); }));
    CHECK(test::throws<std::invalid_argument>([] { (void)tail_errors({}, -1); }));
    CHECK(test::throws<std::invalid_argument>([] {
        (void)tail_errors(std::array{std::numeric_limits<double>::quiet_NaN()});
    }));
    CHECK(test::throws<std::overflow_error>([] { (void)tail_errors(std::array{1e250}); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)exact_svd_errors(wide, 5, 10); }));
    CHECK(test::throws<std::invalid_argument>([] {
        (void)exact_svd_errors({}, std::numeric_limits<std::size_t>::max(), 2);
    }));
    CHECK(test::throws<std::invalid_argument>([] {
        (void)randomized_svd_errors(std::array{std::numeric_limits<double>::infinity()}, 1, 1);
    }));
}
