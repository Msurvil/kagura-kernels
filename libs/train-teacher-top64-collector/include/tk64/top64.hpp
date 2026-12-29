#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace tk64 {

inline constexpr std::size_t k = 64;
inline constexpr double max_logit_error = 1.0 / 16384;
inline constexpr double kl_bound = max_logit_error * max_logit_error / 2;

struct Top64 {
    std::uint32_t vocab_size{};
    std::array<std::uint32_t, k> ids{};
    std::array<float, k> logits{};
    double logsumexp{};
    double p_tail{};

    // In rank order. The omitted tokens retain their original aggregate mass.
    [[nodiscard]] std::array<double, k> probabilities() const noexcept;
    [[nodiscard]] std::array<double, k> log_probabilities() const noexcept;
};

enum class Selection { automatic, scalar };
[[nodiscard]] bool avx2_available() noexcept;

// Scores descend, with lower IDs first on ties. Negative infinity masks a token.
[[nodiscard]] Top64 extract_top64(std::span<const float> logits,
                                  Selection selection = Selection::automatic);

// Accepts finite nonnegative probabilities or weights, with a positive total.
// Returned scores are log weights and logsumexp is the log of the total weight.
[[nodiscard]] Top64 extract_probabilities(std::span<const float> weights,
                                          Selection selection = Selection::automatic);

} // namespace tk64
