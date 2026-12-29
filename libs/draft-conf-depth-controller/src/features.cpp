#include "conf_depth/features.hpp"

#include <cmath>
#include <limits>

namespace conf_depth {
namespace {

template<class T>
std::optional<Features> extract(std::span<const T> top) noexcept {
    if (top.empty() || !(top.front() > 0)) {
        return std::nullopt;
    }

    double previous = 1.0;
    double mass = 0.0;
    double correction = 0.0;
    double entropy = 0.0;
    for (const double p : top) {
        if (!(p >= 0.0 && p <= previous)) {
            return std::nullopt;
        }
        previous = p;
        // Compensate the sum so the mass tolerance also works for large M.
        const double term = p - correction;
        const double sum = mass + term;
        correction = (sum - mass) - term;
        mass = sum;
        if (p > 0.0) {
            entropy -= p * std::log(p);
        }
    }
    if (mass > 1.0 + 8.0 * std::numeric_limits<T>::epsilon()) {
        return std::nullopt;
    }
    const double first = top.front();
    const double second = top.size() > 1 ? top[1] : 0.0;
    return Features{first, first - second, entropy};
}

}  // namespace

std::optional<Features> extract_features(std::span<const float> top) noexcept {
    return extract(top);
}

std::optional<Features> extract_features(std::span<const double> top) noexcept {
    return extract(top);
}

}  // namespace conf_depth
