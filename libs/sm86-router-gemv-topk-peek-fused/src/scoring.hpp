// SPDX-License-Identifier: MIT
#pragma once

#include "router_fused/router.hpp"
#include <cmath>

#if defined(__CUDACC__) || defined(__CUDA__)
#define ROUTER_HD __host__ __device__ inline
#else
#define ROUTER_HD inline
#endif

namespace router_fused::detail {

ROUTER_HD std::uint32_t next_sequence(std::uint32_t sequence) noexcept {
    return sequence == UINT32_MAX ? 1u : sequence + 1u;
}

// Softmax preserves logit order. Sigmoid corrections only affect selection.
ROUTER_HD float rank_score(const Router& router, float logit, int id) noexcept {
    if (router.mode == ScoringMode::Softmax) {
        return logit;
    }
    const float t = expf(-fabsf(logit));
    const float sigmoid = (logit < 0.0f ? t : 1.0f) / (1.0f + t);
    return sigmoid + (router.correction_bias ? router.correction_bias[id] : 0.0f);
}

ROUTER_HD float exponent(ScoringMode mode, float logit) noexcept {
    return mode == ScoringMode::Softmax ? logit : fminf(logit, 0.0f);
}

// Normalize after Top-K. A common exponent shift cancels even for sigmoid,
// keeping the denominator nonzero when all selected logits are very negative.
ROUTER_HD float mass(ScoringMode mode, float logit, float shift) noexcept {
    const float numerator = expf(exponent(mode, logit) - shift);
    return mode == ScoringMode::Softmax ? numerator : numerator / (1.0f + expf(-fabsf(logit)));
}

}  // namespace router_fused::detail
#undef ROUTER_HD
