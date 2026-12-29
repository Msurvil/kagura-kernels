#include "check.hpp"
#include "qhess/diagonal.hpp"
#include "qhess/sensitivity.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

int main() {
    qhess::InputDiagonal inputs(3);
    inputs.observe(std::array{1.0, -2.0, 0.0}, 0.5);
    inputs.observe(std::array{-3.0, 0.0, 4.0}, 2.0);
    test::check(inputs.samples() == 2);
    const std::array expected{18.5, 2.0, 32.0};
    test::check(std::ranges::equal(inputs.diagonal(), expected));

    // Probe the output-space curvature, then expand into weight coordinates.
    qhess::Hutchinson probe(2);
    std::array<double, 2> downstream{};
    const auto trace = probe.estimate(downstream, 5, 11, [](auto z, auto hz) {
        hz[0] = 2.0 * z[0];
        hz[1] = 0.5 * z[1];
    });
    test::check(trace == 2.5);
    std::array<double, 6> weights_h{};
    inputs.expand(downstream, weights_h);
    test::check(weights_h == std::array{37.0, 4.0, 64.0, 9.25, 1.0, 16.0});
    qhess::regularize(weights_h, 0.05);
    const auto weights = std::array{1.0, -0.2, 0.5, -1.0, -0.2, -0.5};
    std::array<qhess::ErrorCurve, 6> individual{};
    const auto result = qhess::estimate_sensitivity(weights, weights_h, individual, 3);
    test::check(result.weight_count == 6);
    test::check(individual[1][0] > individual[4][0]);
    test::check(individual[2][0] > individual[5][0]);

    inputs.reset();
    test::check(inputs.samples() == 0);
    std::array<long double, 3> reference{};
    constexpr std::size_t samples = 4097;
    for (std::size_t t = 0; t < samples; ++t) {
        const double x = static_cast<double>(t % 31) - 15;
        const std::array row{x, x * 1e-7, 1.0};
        const double curvature = static_cast<double>(t % 7) / 4;
        inputs.observe(row, curvature);
        for (std::size_t i = 0; i < row.size(); ++i) {
            reference[i] += 2.0L * curvature * row[i] * row[i];
        }
    }
    test::check(inputs.samples() == samples);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double target = static_cast<double>(reference[i] / samples);
        test::near(inputs.diagonal()[i], target, 1e-13 * target);
    }
}
