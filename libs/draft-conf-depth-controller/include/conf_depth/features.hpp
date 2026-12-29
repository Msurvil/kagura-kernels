#pragma once

#include <optional>
#include <span>

namespace conf_depth {

struct Features {
    double confidence;
    double margin;
    double entropy;
};

// Probabilities are in descending order. Omitted mass contributes no entropy.
[[nodiscard]] std::optional<Features> extract_features(std::span<const float> top) noexcept;
[[nodiscard]] std::optional<Features> extract_features(std::span<const double> top) noexcept;

}  // namespace conf_depth
