// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <cstring>
#include <immintrin.h>

namespace simd_norm::detail {
namespace {

template<Element T>
inline __m256 expand(__m128i bits) noexcept {
    if constexpr (std::same_as<T, fp16>) {
        return _mm256_cvtph_ps(bits);
    } else {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }
}

template<Element T>
inline __m256 load(const T* src) noexcept {
    if constexpr (std::same_as<T, float>) {
        return _mm256_loadu_ps(src);
    } else {
        __m128i bits;
        std::memcpy(&bits, src, sizeof(bits));
        return expand<T>(bits);
    }
}

inline __m128i pack_bf16(__m256 value) noexcept {
    const auto bits = _mm256_castps_si256(value);
    const auto mag = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    const auto nan = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7f800000));
    const auto odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const auto rounded = _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd));
    const auto quiet = _mm256_or_si256(bits, _mm256_set1_epi32(0x400000));
    const auto high = _mm256_srli_epi32(_mm256_blendv_epi8(rounded, quiet, nan), 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(high), _mm256_extracti128_si256(high, 1));
}

// Return the stored value for the residual sum, without a load after the store.
template<Element T>
inline __m256 store(T* dst, __m256 value) noexcept {
    if constexpr (std::same_as<T, float>) {
        _mm256_storeu_ps(dst, value);
        return value;
    } else {
        __m128i bits;
        if constexpr (std::same_as<T, fp16>) {
            bits = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        } else {
            bits = pack_bf16(value);
        }
        std::memcpy(static_cast<void*>(dst), &bits, sizeof(bits));
        return expand<T>(bits);
    }
}

inline double sum4(__m256d v) noexcept {
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

// The first pass optionally updates the residual. The second always reads
// the same rounded values, subtracting the full FP64 mean before squaring.
template<bool Centered, bool Add, Element T>
double reduce_pass(const T* x, T* residual, Region region, double mean) noexcept {
    auto a = _mm256_setzero_pd();
    auto b = _mm256_setzero_pd();
    const auto mu = _mm256_set1_pd(mean);
    double tail = 0;
    for (size_t row = 0; row < region.count; ++row) {
        const size_t base = row * region.stride;
        size_t i = 0;
        for (; i + 8 <= region.width; i += 8) {
            const size_t k = base + i;
            auto v = load(x + k);
            if constexpr (Add) {
                v = store(residual + k, _mm256_add_ps(v, load(residual + k)));
            }
            const auto lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            const auto hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
            if constexpr (Centered) {
                const auto dl = _mm256_sub_pd(lo, mu);
                const auto dh = _mm256_sub_pd(hi, mu);
                a = _mm256_fmadd_pd(dl, dl, a);
                b = _mm256_fmadd_pd(dh, dh, b);
            } else {
                a = _mm256_add_pd(lo, a);
                b = _mm256_add_pd(hi, b);
            }
        }
        for (; i < region.width; ++i) {
            const size_t k = base + i;
            float v = static_cast<float>(x[k]);
            if constexpr (Add) {
                residual[k] = static_cast<T>(v + static_cast<float>(residual[k]));
                v = static_cast<float>(residual[k]);
            }
            const double d = v - mean;
            tail += Centered ? d * d : d;
        }
    }
    return sum4(_mm256_add_pd(a, b)) + tail;
}

// exp(-|v|) = 2^k exp(r), |r| <= ln(2)/2. A degree-seven Taylor
// polynomial on this interval has absolute truncation error below 8e-9.
inline __m256 silu8(__m256 v) noexcept {
    const auto one = _mm256_set1_ps(1.f);
    const auto x = _mm256_max_ps(_mm256_or_ps(v, _mm256_set1_ps(-0.f)), _mm256_set1_ps(-110.f));
    const auto k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.69314718246f), x);
    r = _mm256_fmadd_ps(k, _mm256_set1_ps(1.9046543e-9f), r);
    auto p = _mm256_set1_ps(1.f / 5040);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 720));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    // Keep the exponential normal until after multiplying by negative v.
    const auto exponent = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127 + 40));
    const auto scaled = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23)));
    const auto down = _mm256_set1_ps(0x1p-40f);
    const auto neg = _mm256_mul_ps(_mm256_mul_ps(v, scaled), down);
    const auto out = _mm256_div_ps(_mm256_blendv_ps(v, neg, v), _mm256_fmadd_ps(scaled, down, one));
    // Below -110 the result rounds to negative zero even in FP32.
    return _mm256_blendv_ps(out, _mm256_set1_ps(-0.f),
                            _mm256_cmp_ps(v, _mm256_set1_ps(-110.f), _CMP_LT_OQ));
}

struct Avx2 {
    template<Element T>
    static Stats reduce(const T* x, T* residual, Region region, float eps) noexcept {
        const double count = static_cast<double>(region.count * region.width);
        const double sum = residual ? reduce_pass<false, true>(x, residual, region, 0)
                                    : reduce_pass<false, false>(x, residual, region, 0);
        const double mean = sum / count;
        const double m2 = reduce_pass<true, false>(residual ? residual : x, residual, region, mean);
        return finish(mean, m2, count, eps);
    }

    template<bool Broadcast, Element T>
    static void apply(const T* x, T* y, size_t width, Stats stats, const float* weight,
                      const float* bias, bool silu) noexcept {
        const auto mu = _mm256_set1_pd(stats.mean);
        const auto scale = _mm256_set1_pd(stats.scale);
        auto w = _mm256_set1_ps(Broadcast && weight ? *weight : 1.f);
        auto b = _mm256_set1_ps(Broadcast && bias ? *bias : 0.f);
        size_t i = 0;
        for (; i + 8 <= width; i += 8) {
            const auto v = load(x + i);
            const auto lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            const auto hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
            const auto zl = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(lo, mu), scale));
            const auto zh = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(hi, mu), scale));
            const auto z = _mm256_insertf128_ps(_mm256_castps128_ps256(zl), zh, 1);
            if constexpr (!Broadcast) {
                if (weight) w = _mm256_loadu_ps(weight + i);
                if (bias) b = _mm256_loadu_ps(bias + i);
            }
            const auto value = _mm256_fmadd_ps(z, w, b);
            store(y + i, silu ? silu8(value) : value);
        }
        for (; i < width; ++i) scalar_output<Broadcast>(x, y, i, stats, weight, bias, silu);
    }
};

} // namespace

template<Element T>
void run_avx2(const Job<T>& job) noexcept {
    run<Avx2>(job);
}

template void run_avx2(const Job<float>&) noexcept;
template void run_avx2(const Job<fp16>&) noexcept;
template void run_avx2(const Job<bf16>&) noexcept;

} // namespace simd_norm::detail
