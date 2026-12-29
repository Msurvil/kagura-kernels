#pragma once

#include <cstddef>
#include <span>

namespace grpo {

inline constexpr std::size_t min_group_size = 4;
inline constexpr std::size_t max_group_size = 32;

enum class AdvantageMode {
    standard,
    rank,    // Standardize the average ranks of tied candidates.
    clipped  // Clamp standard advantages to [-clip_limit, clip_limit].
};

struct AdvantageOptions {
    AdvantageMode mode = AdvantageMode::standard;
    double epsilon = 1e-8;
    double clip_limit = 2.0;
};

// Uses population standard deviation. Input and output may overlap.
// Invalid groups or options throw std::invalid_argument before any writes.
void normalize_advantages(std::span<const double> rewards, std::span<double> output,
                          AdvantageOptions options = {});

} // namespace grpo
