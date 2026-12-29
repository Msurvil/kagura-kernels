#pragma once

#include <optional>
#include <span>

namespace iq {

struct metrics {
    double mse;
    double sqnr_db;
    double cosine;
};

// Requires equal, nonempty signals. Empty importance means uniform weights.
[[nodiscard]] std::optional<metrics> evaluate(std::span<const float> reference,
                                              std::span<const float> decoded,
                                              std::span<const float> importance = {}) noexcept;

} // namespace iq
