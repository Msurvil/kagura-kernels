#pragma once

#include "draft_mla/attention.hpp"

#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>

namespace draft_mla::simd {

template<KVElement T>
inline __m256 load8(const T* source) noexcept {
    if constexpr (std::same_as<T, float>) {
        return _mm256_loadu_ps(source);
    } else {
        __m128i packed;
        std::memcpy(&packed, source, sizeof(packed));
        const auto words = _mm256_cvtepu16_epi32(packed);
        if constexpr (std::same_as<T, BFloat16>) {
            return _mm256_castsi256_ps(_mm256_slli_epi32(words, 16));
        } else {
            // Re-bias normal exponents. A subnormal is an integer multiple of 2^-24.
            const auto sign = _mm256_slli_epi32(_mm256_and_si256(words, _mm256_set1_epi32(0x8000)), 16);
            const auto mag = _mm256_and_si256(words, _mm256_set1_epi32(0x7fff));
            const auto e = _mm256_srli_epi32(mag, 10);
            const auto special = _mm256_cmpeq_epi32(e, _mm256_set1_epi32(31));
            const auto bias = _mm256_blendv_epi8(_mm256_set1_epi32(112 << 23),
                                                _mm256_set1_epi32(224 << 23), special);
            const auto normal = _mm256_add_epi32(_mm256_slli_epi32(mag, 13), bias);
            const auto fraction = _mm256_mul_ps(_mm256_cvtepi32_ps(mag), _mm256_set1_ps(0x1p-24f));
            const auto magnitude = _mm256_blendv_epi8(normal, _mm256_castps_si256(fraction),
                                                      _mm256_cmpeq_epi32(e, _mm256_setzero_si256()));
            return _mm256_castsi256_ps(_mm256_or_si256(sign, magnitude));
        }
    }
}

inline float sum(__m256 lanes) noexcept {
    auto x = _mm_add_ps(_mm256_castps256_ps128(lanes), _mm256_extractf128_ps(lanes, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 0x55)));
}

inline __m256 broadcast_max(__m256 lanes) noexcept {
    lanes = _mm256_max_ps(lanes, _mm256_permute2f128_ps(lanes, lanes, 1));
    lanes = _mm256_max_ps(lanes, _mm256_permute_ps(lanes, 0x4e));
    return _mm256_max_ps(lanes, _mm256_permute_ps(lanes, 0xb1));
}

inline __m256 power_of_two(__m256i exponent) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(exponent, _mm256_set1_epi32(127)), 23));
}

// For x <= 0, write x = n ln(2) + r with |r| <= ln(2)/2. At -104 even
// rounding to the closest FP32 subnormal gives zero. This also handles padding.
inline __m256 exp_negative(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(-104.0f));
    const auto n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.69314718246459961f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-1.90465429996e-9f), r);

    auto p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    // Split the exponent so only the final multiplication can underflow.
    const auto k = _mm256_cvttps_epi32(n);
    const auto hi = _mm256_max_epi32(k, _mm256_set1_epi32(-126));
    p = _mm256_mul_ps(p, power_of_two(_mm256_sub_epi32(k, hi)));
    return _mm256_mul_ps(p, power_of_two(hi));
}

inline void softmax(float* row, std::size_t count, ExpMode mode) noexcept {
    const auto padded = (count + 7) & ~std::size_t{7};
    constexpr float excluded = -std::numeric_limits<float>::infinity();
    for (auto i = count; i < padded; ++i) {
        row[i] = excluded;
    }
    auto maximum = _mm256_set1_ps(excluded);
    for (std::size_t i = 0; i < padded; i += 8) {
        maximum = _mm256_max_ps(maximum, _mm256_load_ps(row + i));
    }
    maximum = broadcast_max(maximum);

    // A near-unit maximum can absorb hundreds of tiny weights in FP32.
    // Widen before adding so those weights still affect the denominator.
    auto totals = _mm256_setzero_pd();
    const auto accumulate = [&](__m256 e) {
        const auto low = _mm256_cvtps_pd(_mm256_castps256_ps128(e));
        const auto high = _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1));
        totals = _mm256_add_pd(totals, _mm256_add_pd(low, high));
    };
    if (mode == ExpMode::polynomial) {
        for (std::size_t i = 0; i < padded; i += 8) {
            const auto e = exp_negative(_mm256_sub_ps(_mm256_load_ps(row + i), maximum));
            _mm256_store_ps(row + i, e);
            accumulate(e);
        }
    } else {
        const float peak = _mm_cvtss_f32(_mm256_castps256_ps128(maximum));
        for (std::size_t i = 0; i < padded; ++i) {
            row[i] = std::exp(row[i] - peak);
        }
        for (std::size_t i = 0; i < padded; i += 8) {
            accumulate(_mm256_load_ps(row + i));
        }
    }

    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(totals), _mm256_extractf128_pd(totals, 1));
    const auto denominator = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
    const auto inverse = _mm256_set1_ps(static_cast<float>(1.0 / denominator));
    for (std::size_t i = 0; i < padded; i += 8) {
        _mm256_store_ps(row + i, _mm256_mul_ps(_mm256_load_ps(row + i), inverse));
    }
}

} // namespace draft_mla::simd
