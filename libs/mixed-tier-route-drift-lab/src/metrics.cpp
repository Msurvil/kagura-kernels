#include "route_drift/metrics.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace route_drift {

void detail::validate_persistence(double persistence) {
    if (!(persistence >= 0.0 && persistence <= 1.0)) {
        throw std::invalid_argument("RBO persistence must be in [0,1]");
    }
}

Metrics detail::evaluate(const Route& a, const Route& b, double persistence, Match match) noexcept {
    const auto k = a.size();
    const auto x = a.weights();
    const auto y = b.weights();
    Matches matches;
    match(a.ids(), b.ids(), matches);

    std::array<unsigned, max_k> joined{};
    std::uint32_t seen = 0;
    std::size_t common = 0;
    double minimum = 0.0;
    double maximum = 0.0;
    double l1 = 0.0;
    double dot = 0.0;
    double xx = 0.0;
    double yy = 0.0;

    for (std::size_t i = 0; i < k; ++i) {
        xx += x[i] * x[i];
        yy += y[i] * y[i];
        double other = 0.0;
        if (matches[i] != 0) {
            const auto j = static_cast<std::size_t>(std::countr_zero(matches[i]));
            // This expert first occurs in both prefixes at the later rank.
            ++joined[std::max(i, j)];
            ++common;
            seen |= matches[i];
            other = y[j];
        }
        minimum += std::min(x[i], other);
        maximum += std::max(x[i], other);
        l1 += std::abs(x[i] - other);
        dot += x[i] * other;
    }
    for (std::size_t j = 0; j < k; ++j) {
        if ((seen & (std::uint32_t{1} << j)) == 0) {
            l1 += y[j];
            maximum += y[j];
        }
    }

    const double recall = static_cast<double>(common) / static_cast<double>(k);
    double rbo = recall;
    std::size_t overlap = common;
    for (std::size_t depth = k - 1; depth > 0; --depth) {
        overlap -= joined[depth];
        const double agreement = static_cast<double>(overlap) / static_cast<double>(depth);
        rbo = (1.0 - persistence) * agreement + persistence * rbo;
    }
    return {
        static_cast<double>(common) / static_cast<double>(2 * k - common),
        recall,
        a.ids()[0] == b.ids()[0] ? 1.0 : 0.0,
        minimum / maximum,
        rbo,
        std::min(l1, 2.0),
        std::clamp(1.0 - dot / std::sqrt(xx * yy), 0.0, 1.0)
    };
}

Metrics compare(const Route& baseline, const Route& quantized, double persistence, Backend backend) {
    detail::validate_pair(baseline, quantized);
    detail::validate_persistence(persistence);
    return detail::evaluate(baseline, quantized, persistence, detail::matcher(backend));
}

} // namespace route_drift
