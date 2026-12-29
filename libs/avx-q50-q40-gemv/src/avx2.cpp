// SPDX-License-Identifier: MIT
#include "simd.hpp"

#include <bit>

namespace avxq::detail {
namespace {

struct Avx2Dot {
    static __m256i apply(__m256i magnitudes, __m256i weights) noexcept {
        // Pair sums are at most 2 * 128 * 16 in magnitude, so no saturation.
        const auto pairs = _mm256_maddubs_epi16(magnitudes, weights);
        return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }
};

inline float max_lane(__m256 v) noexcept {
    const auto halves = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const auto pairs = _mm_max_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_max_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

inline __m256i pack_bytes(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    // Both packs operate within 128-bit lanes. Restore sequential byte order.
    const auto bytes = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
    return _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

template<class Block>
inline void quantize(const float* x, Block& dst) noexcept {
    constexpr bool activation = std::is_same_v<Block, BlockQ8_0>;
    constexpr int offset = std::is_same_v<Block, BlockQ4_0> ? 8 : 16;
    const auto sign = _mm256_set1_ps(-0.0f);
    __m256 values[4], magnitudes[4];
    for (size_t i = 0; i < 4; ++i) {
        values[i] = _mm256_loadu_ps(x + i * 8);
        magnitudes[i] = _mm256_andnot_ps(sign, values[i]);
    }
    const float peak = max_lane(_mm256_max_ps(_mm256_max_ps(magnitudes[0], magnitudes[1]),
                                              _mm256_max_ps(magnitudes[2], magnitudes[3])));
    float d;
    if constexpr (activation) {
        d = peak / 127.0f;
    } else {
        // Use the sign of the first maximum, including ties across lanes.
        unsigned mask = 0;
        for (unsigned i = 0; i < 4; ++i) {
            const auto equal = _mm256_cmp_ps(magnitudes[i], _mm256_set1_ps(peak), _CMP_EQ_OQ);
            mask |= static_cast<unsigned>(_mm256_movemask_ps(equal)) << (8 * i);
        }
        d = peak == 0 || !mask ? 0 : x[std::countr_zero(mask)] / -offset;
    }
    dst.d = static_cast<std::uint16_t>(_mm_cvtsi128_si32(
        _mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    const auto inv = _mm256_set1_ps((dst.d & 0x7fff) ? 1.0f / d : 0);
    __m256i q[4];
    for (size_t i = 0; i < 4; ++i) {
        const auto scaled = _mm256_mul_ps(values[i], inv);
        if constexpr (activation) {
            const auto half = _mm256_or_ps(_mm256_set1_ps(0.5f), _mm256_and_ps(scaled, sign));
            q[i] = _mm256_cvttps_epi32(_mm256_add_ps(scaled, half));
        } else {
            q[i] = _mm256_cvttps_epi32(_mm256_add_ps(scaled, _mm256_set1_ps(offset + 0.5f)));
        }
    }
    auto bytes = pack_bytes(q[0], q[1], q[2], q[3]);
    if constexpr (activation) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.qs), bytes);
    } else {
        bytes = _mm256_min_epu8(bytes, _mm256_set1_epi8(2 * offset - 1));
        if constexpr (std::is_same_v<Block, BlockQ5_0>) {
            const int high = _mm256_movemask_epi8(_mm256_slli_epi16(bytes, 3));
            std::memcpy(dst.qh, &high, sizeof high);
            bytes = _mm256_and_si256(bytes, _mm256_set1_epi8(15));
        }
        const auto lo = _mm256_castsi256_si128(bytes);
        const auto hi = _mm_slli_epi16(_mm256_extracti128_si256(bytes, 1), 4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs), _mm_or_si128(lo, hi));
    }
}

} // namespace

void avx2(Problem<BlockQ4_0> p) noexcept { multiply_simd<Avx2Dot>(p); }
void avx2(Problem<BlockQ5_0> p) noexcept { multiply_simd<Avx2Dot>(p); }

BlockQ4_0 pack4_avx2(const float* x) noexcept {
    BlockQ4_0 w;
    quantize(x, w);
    return w;
}

BlockQ5_0 pack5_avx2(const float* x) noexcept {
    BlockQ5_0 w;
    quantize(x, w);
    return w;
}

void pack8_avx2(const float* x, BlockQ8_0* dst, size_t count) noexcept {
    for (size_t b = 0; b < count; ++b) quantize(x + b * QK, dst[b]);
}

} // namespace avxq::detail
