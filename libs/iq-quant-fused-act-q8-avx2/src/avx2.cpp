// SPDX-License-Identifier: MIT
#include "exp_avx2.hpp"
#include "kernels.hpp"

namespace iq_quant::detail {
namespace {

inline __m256 magnitude(__m256 v) noexcept {
    return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
}

inline __m256 activate(__m256 g, __m256 u) noexcept {
    // Only evaluate exp on the nonpositive half-line. Blend on the sign bit.
    const __m256 e = exp_negative(_mm256_or_ps(g, _mm256_set1_ps(-0.0f)));
    const __m256 numerator = _mm256_blendv_ps(g, _mm256_mul_ps(g, e), g);
    const __m256 silu = _mm256_div_ps(numerator, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
    return _mm256_mul_ps(silu, u);
}

inline __m256 saturate(__m256 y) noexcept {
    constexpr float limit = std::numeric_limits<float>::max();
    return _mm256_max_ps(_mm256_set1_ps(-limit), _mm256_min_ps(y, _mm256_set1_ps(limit)));
}

inline float horizontal_max(__m256 v) noexcept {
    __m128 x = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_max_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_max_ss(x, _mm_shuffle_ps(x, x, _MM_SHUFFLE(1, 1, 1, 1))));
}

template<bool Divide>
inline __m256i codes(const float* x, __m256 scale) noexcept {
    const __m256 v = _mm256_loadu_ps(x);
    return _mm256_cvtps_epi32(Divide ? _mm256_div_ps(v, scale) : _mm256_mul_ps(v, scale));
}

// Store 32 signed bytes in input order and return 16 sums of adjacent pairs.
template<bool Divide>
inline __m256i pack32(const float* x, __m256 scale, std::int8_t* dst) noexcept {
    const __m256i lo = _mm256_packs_epi32(codes<Divide>(x, scale), codes<Divide>(x + 8, scale));
    const __m256i hi = _mm256_packs_epi32(codes<Divide>(x + 16, scale), codes<Divide>(x + 24, scale));
    __m256i q = _mm256_packs_epi16(lo, hi);
    if constexpr (Divide) {
        // Rounding a subnormal scale can move the endpoints outside [-127,127].
        q = _mm256_max_epi8(q, _mm256_set1_epi8(-127));
    }
    // Both packs operate separately in each 128-bit lane.
    q = _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), q);
    return _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
}

template<bool Divide>
inline __m256i pack64(const float* x, __m256 scale, std::int8_t* dst) noexcept {
    return _mm256_hadd_epi16(pack32<Divide>(x, scale, dst),
                             pack32<Divide>(x + 32, scale, dst + 32));
}

template<bool Divide>
inline __m256i pack128(const float* x, __m256 scale, std::int8_t* dst) noexcept {
    return _mm256_hadd_epi16(pack64<Divide>(x, scale, dst),
                             pack64<Divide>(x + 64, scale, dst + 64));
}

template<bool Divide>
inline void encode(const float* x, __m256 scale, BlockQ8K& out) noexcept {
    const __m256i sums = _mm256_hadd_epi16(pack128<Divide>(x, scale, out.qs),
                                           pack128<Divide>(x + 128, scale, out.qs + 128));
    // Each lane now holds eight complete subgroup sums, even groups then odd.
    const __m128i even = _mm256_castsi256_si128(sums);
    const __m128i odd = _mm256_extracti128_si256(sums, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.bsums), _mm_unpacklo_epi16(even, odd));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.bsums + 8), _mm_unpackhi_epi16(even, odd));
}

#if defined(_MSC_VER)
__forceinline
#else
[[gnu::always_inline]] inline
#endif
void pack(const float* x, float amax, BlockQ8K& out) noexcept {
    if (amax == 0.0f) {
        out = {};
        return;
    }
    const float d = block_scale(amax);
    out.d = d;
    if (d < std::numeric_limits<float>::min()) {
        // The reciprocal may overflow for subnormals.
        encode<true>(x, _mm256_set1_ps(d), out);
    } else {
        encode<false>(x, _mm256_set1_ps(127.0f / amax), out);
    }
}

void fused(const float* gate, const float* up, BlockQ8K* out, std::size_t blocks) noexcept {
    alignas(32) float tile[kBlockSize];
    for (std::size_t b = 0; b < blocks; ++b) {
        __m256 maxima = _mm256_setzero_ps();
        for (std::size_t j = 0; j < kBlockSize; j += 8) {
            const std::size_t i = b * kBlockSize + j;
            const __m256 y = activate(_mm256_loadu_ps(gate + i), _mm256_loadu_ps(up + i));
            maxima = _mm256_max_ps(maxima, magnitude(y));
            _mm256_store_ps(tile + j, y);
        }
        // The maximum also detects products that overflowed. Saturating the
        // tile only in that case saves two instructions per ordinary vector.
        float amax = horizontal_max(maxima);
        if (amax > std::numeric_limits<float>::max()) {
            for (std::size_t j = 0; j < kBlockSize; j += 8) {
                _mm256_store_ps(tile + j, saturate(_mm256_load_ps(tile + j)));
            }
            amax = std::numeric_limits<float>::max();
        }
        pack(tile, amax, out[b]);
    }
}

void swiglu(const float* gate, const float* up, float* out, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks * kBlockSize; i += 8) {
        const __m256 y = activate(_mm256_loadu_ps(gate + i), _mm256_loadu_ps(up + i));
        _mm256_storeu_ps(out + i, saturate(y));
    }
}

void quantize(const float* x, BlockQ8K* out, std::size_t blocks) noexcept {
    for (std::size_t b = 0; b < blocks; ++b) {
        __m256 maxima = _mm256_setzero_ps();
        for (std::size_t i = 0; i < kBlockSize; i += 8) {
            maxima = _mm256_max_ps(maxima, magnitude(_mm256_loadu_ps(x + i)));
        }
        pack(x, horizontal_max(maxima), out[b]);
        x += kBlockSize;
    }
}

} // namespace

const Kernels avx2{fused, swiglu, quantize};
} // namespace iq_quant::detail
