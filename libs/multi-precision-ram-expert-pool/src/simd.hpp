// SPDX-License-Identifier: MIT
#pragma once
#include "kernels.hpp"
#include "grids.hpp"
#include <immintrin.h>

namespace mpram::detail {
namespace {

inline __m256i activation(const Q8* x) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x->values));
}

// Unsigned magnitudes times signed activations. The largest sum of two
// products is 2*43*127 = 10922, so maddubs cannot saturate here.
inline __m256i products(__m256i mag, __m256i signed_x) noexcept {
#if defined(MPRAM_VNNI)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), mag, signed_x);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(mag, signed_x), _mm256_set1_epi16(1));
#endif
}

inline __m256 accumulate(__m256 sum, __m256i dot, float scale) noexcept {
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(scale), sum);
}

inline float reduce(__m256 sum) noexcept {
    auto v = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
}

float mx_dot(const Byte* w, const Q8* x, std::size_t n) noexcept {
    const auto lut = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(e2m1)));
    auto sum = _mm256_setzero_ps();
    for (; n; n -= 32, w += sizeof(MXFP4), ++x) {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
        const auto split = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
        const auto weights = _mm256_shuffle_epi8(lut, _mm256_and_si256(split, _mm256_set1_epi8(15)));
        const auto dot = products(_mm256_abs_epi8(weights), _mm256_sign_epi8(activation(x), weights));
        sum = accumulate(sum, dot, mx_scale[*w] * x->scale);
    }
    return reduce(sum);
}

// Multipliers indexed by the high nibble of each 32-weight header.
constexpr float iq2_mul[] = {0.125f,0.375f,0.625f,0.875f,1.125f,1.375f,1.625f,1.875f,
                             2.125f,2.375f,2.625f,2.875f,3.125f,3.375f,3.625f,3.875f};
constexpr float iq1_mul[] = {0.125f,0.375f,0.625f,0.875f,1.125f,1.375f,1.625f,1.875f};
constexpr char iq1_delta[] = {1, -1};

inline std::int64_t signs_at(unsigned i) noexcept {
    return std::bit_cast<std::int64_t>(signs.lanes[i & 127]);
}

float iq2_dot(const Byte* w, const Q8* x, std::size_t n) noexcept {
    auto sum = _mm256_setzero_ps();
    for (; n; n -= 256, w += sizeof(IQ2_XXS)) {
        const float d = half(load16(w));
        for (int b = 0; b < 8; ++b, ++x) {
            const Byte* p = w + 2 + 8*b;
            const auto a = load32(p + 4);
            const auto grid = _mm256_set_epi64x(iq2xxs_grid[p[3]], iq2xxs_grid[p[2]],
                                                 iq2xxs_grid[p[1]], iq2xxs_grid[p[0]]);
            const auto sign = _mm256_set_epi64x(signs_at(a >> 21), signs_at(a >> 14),
                                                 signs_at(a >> 7), signs_at(a));
            const auto dot = products(grid, _mm256_sign_epi8(activation(x), sign));
            sum = accumulate(sum, dot, d * iq2_mul[a >> 28] * x->scale);
        }
    }
    return reduce(sum);
}

inline std::int64_t iq1_at(Byte low, unsigned high) noexcept {
    return std::bit_cast<std::int64_t>(iq1s_grid[low | ((high & 7) << 8)]);
}

float iq1_dot(const Byte* w, const Q8* x, std::size_t n) noexcept {
    auto sum = _mm256_setzero_ps();
    for (; n; n -= 256, w += sizeof(IQ1_S)) {
        const float d = half(load16(w));
        for (int b = 0; b < 8; ++b, ++x) {
            const auto h = load16(w + 34 + 2*b);
            const Byte* p = w + 2 + 4*b;
            const auto grid = _mm256_set_epi64x(iq1_at(p[3], h >> 9), iq1_at(p[2], h >> 6),
                                                 iq1_at(p[1], h >> 3), iq1_at(p[0], h));
            // Ternary lanes select -8, 0, or 8. Add the delta in eighths.
            const auto scaled = _mm256_sign_epi8(_mm256_set1_epi8(8), grid);
            const auto delta = _mm256_set1_epi8(iq1_delta[h >> 15]);
            const auto weights = _mm256_add_epi8(scaled, delta);
            const auto dot = products(_mm256_abs_epi8(weights), _mm256_sign_epi8(activation(x), weights));
            sum = accumulate(sum, dot, d * iq1_mul[(h >> 12) & 7] * x->scale);
        }
    }
    return reduce(sum);
}

} // namespace
} // namespace mpram::detail
