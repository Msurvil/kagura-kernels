#include "spec_draft/uncertainty.hpp"

#include <cmath>

namespace spec_draft {
namespace {

template<class T>
std::optional<Uncertainty> estimate_impl(std::span<const T> probabilities) noexcept {
    Uncertainty result{};
    double second = 0.0;
    double total = 0.0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        const double p = probabilities[i];
        if (!(p >= 0.0 && p <= 1.0)) {
            return std::nullopt;
        }
        if (p > result.p_max) {
            second = result.p_max;
            result.p_max = p;
            result.top_index = i;
        } else if (p > second) {
            second = p;
        }
        total += p;
        if (p > 0.0) {
            result.entropy -= p * std::log(p);
        }
    }
    // Allow rounding in lists of single-precision probabilities.
    if (total == 0.0 || total > 1.0 + 1e-6) {
        return std::nullopt;
    }
    result.margin = result.p_max - second;
    return result;
}

} // namespace

std::optional<Uncertainty> estimate(std::span<const double> top_m) noexcept {
    return estimate_impl(top_m);
}

std::optional<Uncertainty> estimate(std::span<const float> top_m) noexcept {
    return estimate_impl(top_m);
}

} // namespace spec_draft
