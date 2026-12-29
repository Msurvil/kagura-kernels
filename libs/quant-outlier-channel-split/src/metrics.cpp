#include "ocs/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ocs {

Quality measure(std::span<const float> reference, std::span<const float> approximation) {
    if (reference.empty() || reference.size() != approximation.size())
        throw std::invalid_argument("quality requires equal nonempty spans");
    double signal = 0, noise = 0, power = 0, dot = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double x = reference[i], y = approximation[i];
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::invalid_argument("quality requires finite values");
        signal += x * x;
        noise += (x - y) * (x - y);
        power += y * y;
        dot += x * y;
    }
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (noise == 0) return {inf, 1.0};
    if (signal == 0) return {-inf, 0.0};
    const double cosine = power == 0 ? 0 : std::clamp(dot / std::sqrt(signal * power), -1.0, 1.0);
    return {10 * std::log10(signal / noise), cosine};
}

} // namespace ocs
