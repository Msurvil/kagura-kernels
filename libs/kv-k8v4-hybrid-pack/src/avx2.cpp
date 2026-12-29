// SPDX-License-Identifier: MIT
#include "decode.hpp"
#include "half.hpp"
#include "kernels.hpp"

#include <immintrin.h>

namespace k8v4::detail {
namespace {

struct Vectors {
    __m256 a, b, c, d;
};

inline Vectors load(const float* src) noexcept {
    return {_mm256_loadu_ps(src), _mm256_loadu_ps(src + 8),
            _mm256_loadu_ps(src + 16), _mm256_loadu_ps(src + 24)};
}

template<bool Max>
inline __m256 extreme(__m256 x, __m256 y) noexcept {
    if constexpr (Max) return _mm256_max_ps(x, y);
    else return _mm256_min_ps(x, y);
}

template<bool Max>
inline float reduce(Vectors x) noexcept {
    const __m256 v = extreme<Max>(extreme<Max>(x.a, x.b), extreme<Max>(x.c, x.d));
    const auto pair = [](__m128 a, __m128 b) {
        if constexpr (Max) return _mm_max_ps(a, b);
        else return _mm_min_ps(a, b);
    };
    __m128 r = pair(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = pair(r, _mm_movehl_ps(r, r));
    r = pair(r, _mm_shuffle_ps(r, r, 1));
    return _mm_cvtss_f32(r);
}

template<bool Key>
inline __m256i quantize(Vectors x, float base, float inv) noexcept {
    const __m256 offset = _mm256_set1_ps(base);
    const __m256 step = _mm256_set1_ps(inv);
    const __m256 lower = _mm256_set1_ps(Key ? -127.0f : 0.0f);
    const __m256 upper = _mm256_set1_ps(Key ? 127.0f : 15.0f);
    const auto codes = [=](__m256 v) {
        if constexpr (!Key) v = _mm256_sub_ps(v, offset);
        v = _mm256_mul_ps(v, step);
        return _mm256_cvtps_epi32(_mm256_max_ps(lower, _mm256_min_ps(upper, v)));
    };
    const __m256i ab = _mm256_packs_epi32(codes(x.a), codes(x.b));
    const __m256i cd = _mm256_packs_epi32(codes(x.c), codes(x.d));
    // Each pack operates on two independent 128-bit lanes. Interleave their
    // four-byte groups to restore dimensions 0..31 before writing the block.
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd),
                                       _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

void pack_k(const float* src, BlockK8* dst, std::size_t n) noexcept {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (std::size_t b = 0; b < n; ++b, src += block_size) {
        const Vectors x = load(src);
        const float peak = reduce<true>({_mm256_andnot_ps(sign, x.a), _mm256_andnot_ps(sign, x.b),
                                         _mm256_andnot_ps(sign, x.c), _mm256_andnot_ps(sign, x.d)});
        dst[b].scale = encode_scale(peak / 127.0f);
        const __m256i bytes = quantize<true>(x, 0.0f, inverse_scale(dst[b].scale));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].qs), bytes);
    }
}

void pack_v(const float* src, BlockV4* dst, std::size_t n) noexcept {
    for (std::size_t b = 0; b < n; ++b, src += block_size) {
        const Vectors x = load(src);
        const float lo = reduce<false>(x);
        const float hi = reduce<true>(x);
        dst[b].min_val = to_half(lo == 0.0f ? 0.0f : lo);
        dst[b].scale = value_scale(lo, hi);
        const __m256i bytes = quantize<false>(x, from_half(dst[b].min_val),
                                              inverse_scale(dst[b].scale));
        // Multiply adjacent codes by 1 and 16, then sum into 16-bit lanes.
        const __m256i pairs = _mm256_maddubs_epi16(bytes, _mm256_set1_epi16(0x1001));
        const __m128i packed = _mm_packus_epi16(_mm256_castsi256_si128(pairs),
                                                _mm256_extracti128_si256(pairs, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs), packed);
    }
}

inline __m256 key8(const std::int8_t* src, __m256 scale) noexcept {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src));
    return _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)));
}

void unpack_k(const BlockK8* src, float* dst, std::size_t n) noexcept {
    for (std::size_t b = 0; b < n; ++b, dst += block_size) {
        const __m256 scale = _mm256_set1_ps(from_half(src[b].scale));
        for (std::size_t j = 0; j < block_size; j += 8)
            _mm256_storeu_ps(dst + j, key8(src[b].qs + j, scale));
    }
}

float dot(const float* q, const BlockK8* key, std::size_t n) noexcept {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (std::size_t i = 0; i < n; ++i, q += block_size) {
        const auto* src = key[i].qs;
        const __m256 scale = _mm256_set1_ps(from_half(key[i].scale));
        a = _mm256_fmadd_ps(_mm256_loadu_ps(q), key8(src, scale), a);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(q + 8), key8(src + 8, scale), b);
        c = _mm256_fmadd_ps(_mm256_loadu_ps(q + 16), key8(src + 16, scale), c);
        d = _mm256_fmadd_ps(_mm256_loadu_ps(q + 24), key8(src + 24, scale), d);
    }
    const __m256 v = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
}

template<bool Add>
void apply_v(const BlockV4* src, float weight, float* dst, std::size_t n) noexcept {
    const __m256 w = _mm256_set1_ps(weight);
    const __m128i mask = _mm_set1_epi8(15);
    for (std::size_t b = 0; b < n; ++b, dst += block_size) {
        const __m256 scale = _mm256_set1_ps(from_half(src[b].scale));
        const __m256 base = _mm256_set1_ps(from_half(src[b].min_val));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src[b].qs));
        const __m128i even = _mm_and_si128(packed, mask);
        const __m128i odd = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        const auto write8 = [=](__m128i bytes, float* out) {
            const __m256 codes = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
            __m256 v = _mm256_fmadd_ps(scale, codes, base);
            if constexpr (Add) v = _mm256_fmadd_ps(w, v, _mm256_loadu_ps(out));
            _mm256_storeu_ps(out, v);
        };
        const __m128i lo = _mm_unpacklo_epi8(even, odd);
        const __m128i hi = _mm_unpackhi_epi8(even, odd);
        write8(lo, dst);
        write8(_mm_srli_si128(lo, 8), dst + 8);
        write8(hi, dst + 16);
        write8(_mm_srli_si128(hi, 8), dst + 24);
    }
}

void unpack_v(const BlockV4* src, float* dst, std::size_t n) noexcept {
    apply_v<false>(src, 1.0f, dst, n);
}

}  // namespace

constinit const Kernels avx2{
    pack_k, unpack_k, pack_v, unpack_v, dot, apply_v<true>, decode<dot, apply_v<true>>
};

}  // namespace k8v4::detail
