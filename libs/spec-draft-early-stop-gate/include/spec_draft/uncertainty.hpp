#pragma once

#include <cstddef>
#include <optional>
#include <span>

namespace spec_draft {

struct Uncertainty {
    double p_max;
    double margin;
    double entropy; // Nats, omitting unreported mass.
    std::size_t top_index;
};

// Input can be unsorted. Equal maxima favor the earliest input position.
// Empty, invalid or zero-mass distributions have no estimate.
[[nodiscard]] std::optional<Uncertainty> estimate(std::span<const double> top_m) noexcept;
[[nodiscard]] std::optional<Uncertainty> estimate(std::span<const float> top_m) noexcept;

} // namespace spec_draft
