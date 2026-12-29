#include <iq/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace iq {

std::optional<metrics> evaluate(std::span<const float> reference,
                                std::span<const float> decoded,
                                std::span<const float> importance) noexcept {
    if (reference.empty() || decoded.size() != reference.size() ||
        (!importance.empty() && importance.size() != reference.size())) {
        return std::nullopt;
    }
    double norm_x = 0, norm_y = 0, dot = 0, error = 0, total = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double x = reference[i], y = decoded[i];
        const double w = importance.empty() ? 1.0 : importance[i];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || w < 0) {
            return std::nullopt;
        }
        norm_x += w * x * x;
        norm_y += w * y * y;
        dot += w * x * y;
        error += w * (x - y) * (x - y);
        total += w;
    }
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const double db = error == 0 ? infinity : norm_x == 0 ? -infinity
                                                        : 10 * std::log10(norm_x / error);
    const double cosine = norm_x == 0 || norm_y == 0 ? double(norm_x == norm_y)
        : std::clamp(dot / (std::sqrt(norm_x) * std::sqrt(norm_y)), -1.0, 1.0);
    return metrics{total == 0 ? 0 : error / total, db, cosine};
}

} // namespace iq
