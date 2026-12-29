#pragma once

#include <cstddef>
#include <span>

namespace prompt_skip {

enum class Backend { automatic, scalar, avx2 };

[[nodiscard]] bool avx2_available() noexcept;

struct Weights {
    float token_norm = 1.0f;
    float entropy = 1.0f;
    float delta_norm = 1.0f;
};

// Contiguous row-major matrices. A zero coefficient disables its input.
struct Features {
    std::size_t width = 0;
    std::size_t experts = 0;
    std::span<const float> tokens{};        // [rows, width]
    std::span<const float> probabilities{}; // [rows, experts]
    std::span<const float> deltas{};        // [rows, width]
};

// Weighted sum of the two L2 norms and routing entropy in nats.
// The number of rows is scores.size(). Invalid inputs throw invalid_argument.
void score_tokens(const Features& features, Weights weights, std::span<double> scores,
                  Backend backend = Backend::automatic);

} // namespace prompt_skip
