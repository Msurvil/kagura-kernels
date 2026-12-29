#include "check.hpp"
#include "qhess/diagonal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <span>

int main() {
    // For a quadratic, the centered difference at z equals (D z)[i] exactly.
    // All coefficients here are dyadic, including one negative and one zero.
    constexpr std::array d{0.0, 0.125, 4.0, -2.0, 32.5, 0.25};
    const auto f = [&](std::span<const double> z, std::size_t axis, double step) {
        double sum = 0;
        for (std::size_t i = 0; i < d.size(); ++i) {
            const double w = z[i] + (axis == i ? step : 0.0);
            sum += 0.5 * w * d[i] * w;
        }
        return sum;
    };
    auto product = [&](auto z, auto hz) {
        for (std::size_t i = 0; i < d.size(); ++i) {
            test::check(std::abs(z[i]) == 1.0);
            hz[i] = (f(z, i, 1.0) - f(z, i, -1.0)) * 0.5;
        }
    };
    qhess::Hutchinson quadratic(d.size());
    std::array<double, d.size()> diag{};
    for (const auto probes : {1U, 2U, 97U}) {
        const double trace = quadratic.estimate(diag, probes, 91, product);
        test::check(diag == d);
        test::check(trace == std::accumulate(d.begin(), d.end(), 0.0));
    }

    // Exercise multiple words of random signs and non-dyadic coefficients.
    std::array<double, 133> wide{};
    qhess::Hutchinson many(wide.size());
    many.estimate(wide, 11, 7, [](auto z, auto hz) {
        for (std::size_t i = 0; i < z.size(); ++i) {
            hz[i] = (0.1 + static_cast<double>(i)) * z[i];
        }
    });
    for (std::size_t i = 0; i < wide.size(); ++i) {
        test::check(wide[i] == 0.1 + static_cast<double>(i));
    }

    // The off-diagonal terms vanish in expectation, not on a single probe.
    const auto dense = [](auto z, auto hz) {
        hz[0] = 3.0 * z[0] + z[1];
        hz[1] = z[0] + 5.0 * z[1] - 0.5 * z[2];
        hz[2] = -0.5 * z[1] + 2.0 * z[2];
    };
    qhess::Hutchinson probe(3);
    std::array<double, 3> a{}, b{};
    const double trace = probe.estimate(a, 32768, 123, dense);
    test::check(trace == probe.estimate(b, 32768, 123, dense));
    test::check(a == b);
    test::near(a[0], 3, 0.025);
    test::near(a[1], 5, 0.025);
    test::near(a[2], 2, 0.025);
    test::near(trace, 10, 0.05);
    probe.estimate(b, 32768, 777, dense);
    test::check(a != b);
}
