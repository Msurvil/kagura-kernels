#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace draft_kl {

inline constexpr std::size_t min_k = 16;
inline constexpr std::size_t max_k = 64;
inline constexpr double mass_tolerance = 1e-6;

struct TokenProbability {
    std::uint32_t id;
    double probability;
};

enum class TopKMass {
    Unit,        // Each list must already sum to one within mass_tolerance.
    Conditional  // Condition each distribution on its own retained tokens.
};

enum class InputError { None, Size, Probability, Mass, DuplicateToken };

struct Metrics {
    double kl = std::numeric_limits<double>::quiet_NaN();
    double jsd = std::numeric_limits<double>::quiet_NaN();
    bool top1_match = false;
    InputError error = InputError::None;

    // Positive infinite KL is valid when the draft misses target support.
    [[nodiscard]] bool valid() const noexcept;
};

// Both divergences use natural logarithms. Ties favor the lowest token ID.
[[nodiscard]] Metrics measure_dense(std::span<const double> target,
                                    std::span<const double> draft) noexcept;
[[nodiscard]] Metrics measure_dense(std::span<const float> target,
                                    std::span<const float> draft) noexcept;

// Lists may have different lengths and orders. Missing IDs have probability zero.
[[nodiscard]] Metrics measure_top_k(std::span<const TokenProbability> target,
                                    std::span<const TokenProbability> draft,
                                    TopKMass mass = TopKMass::Unit) noexcept;

}  // namespace draft_kl
