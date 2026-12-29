// SPDX-License-Identifier: MIT
#include "quant_calibration_stats.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t side = 4096;
constexpr std::size_t elements = side * side;

template<class F>
double measure(std::string_view label, std::size_t count, F operation) {
    using Clock = std::chrono::steady_clock;
    double checksum = operation(); // Untimed warm-up.
    std::array<double, 5> times{};
    for (double& ms : times) {
        const auto start = Clock::now();
        checksum += operation();
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    const double median = times[times.size() / 2];
    std::cout << std::left << std::setw(36) << label << std::right << std::fixed
              << std::setprecision(3) << std::setw(12) << median
              << std::setw(16) << static_cast<double>(count) / (1000 * median) << '\n';
    return checksum;
}
} // namespace

int main() {
    using namespace qcs;
    std::mt19937 random(42);
    std::normal_distribution<float> normal;
    // Both matrices store their shared channel dimension last (X and W^T).
    std::vector<float> x(elements), weights(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        x[i] = normal(random) * (i % 1000 == 0 ? 20.0f : 1.0f);
        weights[i] = normal(random);
    }

    std::cout << "4096 x 4096, median of 5 after warm-up\n"
              << std::left << std::setw(36) << "Operation" << std::right
              << std::setw(12) << "ms" << std::setw(16) << "M elements/s" << '\n';
    double checksum = measure("AbsMax per tensor", elements, [&] {
        AbsMaxObserver o;
        o.update(x);
        return o.stats()[0].absmax;
    });
    auto channels = AbsMaxObserver::per_channel(side);
    auto observe = [&](const auto& matrix, auto& out) {
        channels.reset();
        channels.update(matrix);
        for (std::size_t i = 0; i < side; ++i) out[i] = channels.stats()[i].absmax;
    };
    std::vector<float> acts(side), params(side), scales(side);
    checksum += measure("AbsMax per channel", elements, [&] {
        observe(x, acts);
        return acts.front();
    });
    auto histogram = [&](HistogramMode mode) {
        HistogramObserver h(mode);
        h.update(x);
        return static_cast<double>(h.bins()[0]) + h.absmax();
    };
    checksum += measure("Histogram exact update", elements, [&] {
        return histogram(HistogramMode::Exact);
    });
    checksum += measure("Histogram bins-only update", elements, [&] {
        return histogram(HistogramMode::BinsOnly);
    });
    checksum += measure("MSE symmetric INT8", elements, [&] {
        return solve_mse_scale_symmetric(x, QuantTarget::INT8).scale;
    });
    checksum += measure("MSE asymmetric INT4", elements, [&] {
        return solve_mse_scale_asymmetric(x, QuantTarget::INT4).scale;
    });
    auto migrate = [&] {
        compute_smoothquant_scales(acts, params, 0.5, 1e-6, scales);
        return scales.front();
    };
    checksum += measure("SmoothQuant incl. X and W stats", 2 * elements, [&] {
        observe(x, acts);
        observe(weights, params);
        return migrate();
    });
    checksum += measure("SmoothQuant scales (channel pairs)", side, migrate);
    std::cout << "Checksum " << checksum << '\n';
}
