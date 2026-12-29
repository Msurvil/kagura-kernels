// SPDX-License-Identifier: MIT
#pragma once

#include "ssm_scan.hpp"

#include <cmath>

namespace ssm_scan::detail {
namespace {

inline double inverse_norm(const float* x, std::size_t n) noexcept {
    double squared = 0;
    for (std::size_t i = 0; i < n; ++i) squared += static_cast<double>(x[i]) * x[i];
    return squared == 0 ? 1 : 1 / std::sqrt(squared);
}

struct DeltaHead {
    std::size_t dk, dv;
    const float *q, *k, *v;
    double q_scale, k_scale, alpha, beta;
};

inline void delta_column(const DeltaHead& h, float* state, float* out,
                         std::size_t j) noexcept {
    double prediction = 0;
    for (std::size_t i = 0; i < h.dk; ++i) {
        const double decayed = h.alpha * state[i * h.dv + j];
        prediction = std::fma(h.k[i] * h.k_scale, decayed, prediction);
    }
    const double residual = h.beta * (h.v[j] - prediction);
    double result = 0;
    for (std::size_t i = 0; i < h.dk; ++i) {
        auto& cell = state[i * h.dv + j];
        const double updated = std::fma(h.k[i] * h.k_scale, residual, h.alpha * cell);
        result = std::fma(h.q[i] * h.q_scale, updated, result);
        cell = static_cast<float>(updated);
    }
    out[j] = static_cast<float>(result);
}

template<auto ProcessHead>
void delta(const GatedDelta& p, float* state, float* out) noexcept {
    for (std::size_t a = 0; a < p.heads; ++a) {
        const float* q = p.q.data() + a * p.dk;
        const float* k = p.k.data() + a * p.dk;
        const DeltaHead h{p.dk, p.dv, q, k, p.v.data() + a * p.dv,
                          p.normalize_qk ? inverse_norm(q, p.dk) : 1,
                          p.normalize_qk ? inverse_norm(k, p.dk) : 1,
                          p.alpha[a], p.beta[a]};
        ProcessHead(h, state + a * p.dk * p.dv, out + a * p.dv);
    }
}

} // namespace
} // namespace ssm_scan::detail
