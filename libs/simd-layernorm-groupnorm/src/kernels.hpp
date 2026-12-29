// SPDX-License-Identifier: MIT
#pragma once

#include <simd_norm/norm.hpp>

#include <cmath>

namespace simd_norm::detail {

using std::size_t;

template<Element T>
struct Job {
    const T* x;
    T* residual;
    T* y;
    size_t n, c, l, groups;
    Layout layout;
    bool silu;
    Options options;
};

// One statistical population consists of 'count' contiguous spans.
struct Region {
    size_t count, width, stride;
};

struct Stats {
    double mean, scale;
};

inline Stats finish(double mean, double m2, double count, float eps) noexcept {
    const double denom = m2 / count + eps;
    return {mean, denom == 0 ? 0 : 1.0 / std::sqrt(denom)};
}

inline float activate(float value) noexcept {
    if (value < -110.f) return -0.f;
    const double v = value;
    const double t = std::exp(-std::abs(v));
    return static_cast<float>((v < 0 ? v * t : v) / (1.0 + t));
}

template<bool Broadcast, Element T>
inline void scalar_output(const T* x, T* y, size_t i, Stats stats,
                          const float* weight, const float* bias, bool silu) noexcept {
    const size_t k = Broadcast ? 0 : i;
    const auto z = static_cast<float>((static_cast<double>(static_cast<float>(x[i]))
                                       - stats.mean) * stats.scale);
    const float value = std::fma(z, weight ? weight[k] : 1.f, bias ? bias[k] : 0.f);
    y[i] = static_cast<T>(silu ? activate(value) : value);
}

// LayerNorm is NLC with L = G = 1. NCL groups reduce contiguously but
// broadcast one affine pair per channel. NLC groups use strided spans.
template<class Kernel, Element T>
void run(const Job<T>& job) noexcept {
    const auto& opt = job.options;
    const size_t channels = job.c / job.groups;
    const bool planar = job.layout == Layout::NCL && job.l > 1;
    const bool contiguous = planar || job.groups == 1;
    const Region region = contiguous ? Region{1, channels * job.l, 0}
                                     : Region{job.l, channels, job.c};
    for (size_t n = 0; n < job.n; ++n) {
        for (size_t c = 0; c < job.c; c += channels) {
            const size_t base = n * job.c * job.l + (planar ? c * job.l : c);
            const T* x = job.x + base;
            T* residual = job.residual ? job.residual + base : nullptr;
            const Stats stats = Kernel::reduce(x, residual, region, opt.eps);
            const T* input = residual ? residual : x;
            T* y = job.y + base;
            if (planar) {
                for (size_t k = 0; k < channels; ++k) {
                    const size_t offset = k * job.l;
                    Kernel::template apply<true>(input + offset, y + offset, job.l, stats,
                        opt.weight ? opt.weight + c + k : nullptr,
                        opt.bias ? opt.bias + c + k : nullptr, job.silu);
                }
            } else {
                for (size_t l = 0; l < job.l; ++l) {
                    const size_t offset = l * job.c;
                    Kernel::template apply<false>(input + offset, y + offset, channels, stats,
                        opt.weight ? opt.weight + c : nullptr,
                        opt.bias ? opt.bias + c : nullptr, job.silu);
                }
            }
        }
    }
}

#ifdef SIMD_NORM_HAS_AVX2
template<Element T>
void run_avx2(const Job<T>& job) noexcept;
#endif

} // namespace simd_norm::detail
