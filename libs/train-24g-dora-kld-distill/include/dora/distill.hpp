#pragma once

#include <cstddef>
#include <span>

#include "dora/backend.hpp"

namespace dora {

inline constexpr std::size_t top_k = 64;

// Probabilities are already at the requested temperature. The tail is
// the sum over all tokens absent from indices.
struct Teacher {
    std::span<const std::size_t> indices;
    std::span<const double> probabilities;
    double tail;
};

struct LossOptions {
    double temperature = 1.0;
    double kl_weight = 1.0;
    double jsd_weight = 1.0;
};

struct Loss {
    double kl, jsd; // Unweighted divergences in nats.
    double total;   // T^2 * (kl_weight * kl + jsd_weight * jsd)
};

// Overwrites d_logits with the gradient of total w.r.t. unscaled logits.
// The output must not overlap the inputs.
[[nodiscard]] Loss distill(const Teacher& teacher, std::span<const double> logits,
                           std::span<double> d_logits, LossOptions options = {},
                           Backend backend = Backend::automatic);

} // namespace dora
