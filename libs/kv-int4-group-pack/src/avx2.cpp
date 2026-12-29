// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <immintrin.h>

namespace kv_int4::detail {
namespace {

inline __m256 load_samples(const float* src) noexcept {
    const __m256 x = _mm256_loadu_ps(src);
    const __m256 clean = _mm256_and_ps(x, _mm256_cmp_ps(x, x, _CMP_ORD_Q));
    return _mm256_min_ps(_mm256_max_ps(clean, _mm256_set1_ps(-half_max)),
                         _mm256_set1_ps(half_max));
}

template<bool Minimum>
inline float reduce_extreme(__m256 v) noexcept {
    const auto combine = [](__m128 x, __m128 y) {
        if constexpr (Minimum) return _mm_min_ps(x, y);
        else return _mm_max_ps(x, y);
    };
    __m128 x = combine(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = combine(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(combine(x, _mm_shuffle_ps(x, x, 0x55)));
}

template<class Block>
void pack(const float* src, Block* dst, std::size_t count) noexcept {
    for (std::size_t b = 0; b < count; ++b, src += group_size) {
        const __m256 x0 = load_samples(src);
        const __m256 x1 = load_samples(src + 8);
        const __m256 x2 = load_samples(src + 16);
        const __m256 x3 = load_samples(src + 24);
        const float lo = reduce_extreme<true>(_mm256_min_ps(_mm256_min_ps(x0, x1),
                                                            _mm256_min_ps(x2, x3)));
        const float hi = reduce_extreme<false>(_mm256_max_ps(_mm256_max_ps(x0, x1),
                                                              _mm256_max_ps(x2, x3)));
        const auto q = init_block(dst[b], lo, hi);
        const __m256 offset = _mm256_set1_ps(q.offset);
        const __m256 inverse = _mm256_set1_ps(q.inverse);
        const auto code = [=](__m256 x) {
            if constexpr (asymmetric<Block>) x = _mm256_sub_ps(x, offset);
            __m256i n = _mm256_cvtps_epi32(_mm256_mul_ps(x, inverse));
            if constexpr (!asymmetric<Block>) n = _mm256_add_epi32(n, _mm256_set1_epi32(8));
            return n;
        };
        const __m256i a = _mm256_packs_epi32(code(x0), code(x1));
        const __m256i c = _mm256_packs_epi32(code(x2), code(x3));
        // Saturation handles negative codes. Undo the lane-local pack order
        // before combining adjacent bytes with the multipliers [1, 16].
        const __m256i bytes = _mm256_min_epu8(_mm256_packus_epi16(a, c), _mm256_set1_epi8(15));
        const __m256i ordered = _mm256_permutevar8x32_epi32(
            bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        const __m256i pairs = _mm256_maddubs_epi16(ordered, _mm256_set1_epi16(0x1001));
        const __m128i packed = _mm_packus_epi16(_mm256_castsi256_si128(pairs),
                                                _mm256_extracti128_si256(pairs, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs), packed);
    }
}

template<class Block>
inline __m256 expand(__m128i codes, __m256 scale, __m256 offset) noexcept {
    if constexpr (asymmetric<Block>) {
        const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(codes));
        return _mm256_fmadd_ps(q, scale, offset);
    } else {
        const __m128i signed_codes = _mm_sub_epi8(codes, _mm_set1_epi8(8));
        return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed_codes)), scale);
    }
}

// Decode directly into the operations on four successive vectors of eight.
template<class Block, class Consumer>
inline void decode(const Block* src, std::size_t count, Consumer consume) noexcept {
    const __m128i mask = _mm_set1_epi8(15);
    for (std::size_t b = 0; b < count; ++b) {
        const __m256 scale = _mm256_set1_ps(decode_half(src[b].scale));
        __m256 offset = _mm256_setzero_ps();
        if constexpr (asymmetric<Block>) offset = _mm256_set1_ps(decode_half(src[b].zero_min));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src[b].qs));
        const __m128i lo = _mm_and_si128(packed, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        const __m128i a = _mm_unpacklo_epi8(lo, hi);
        const __m128i c = _mm_unpackhi_epi8(lo, hi);
        const std::size_t pos = group_size * b;
        consume(pos,      0, expand<Block>(a, scale, offset));
        consume(pos + 8,  1, expand<Block>(_mm_srli_si128(a, 8), scale, offset));
        consume(pos + 16, 2, expand<Block>(c, scale, offset));
        consume(pos + 24, 3, expand<Block>(_mm_srli_si128(c, 8), scale, offset));
    }
}

template<class Block>
void unpack(const Block* src, float* dst, std::size_t count) noexcept {
    decode(src, count, [=](std::size_t i, int, __m256 x) { _mm256_storeu_ps(dst + i, x); });
}

template<class Block>
float dot(const float* query, const Block* keys, std::size_t count) noexcept {
    __m256 sums[4]{};
    decode(keys, count, [&](std::size_t i, int lane, __m256 x) {
        sums[lane] = _mm256_fmadd_ps(_mm256_loadu_ps(query + i), x, sums[lane]);
    });
    const __m256 s = _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]),
                                    _mm256_add_ps(sums[2], sums[3]));
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 0x55)));
}

template<class Block>
void accum(float* out, float weight, const Block* values, std::size_t count) noexcept {
    const __m256 w = _mm256_set1_ps(weight);
    decode(values, count, [=](std::size_t i, int, __m256 x) {
        const __m256 result = _mm256_fmadd_ps(x, w, _mm256_loadu_ps(out + i));
        _mm256_storeu_ps(out + i, result);
    });
}

}  // namespace

const BackendKernels avx2{{pack, unpack, dot, accum}, {pack, unpack, dot, accum}};

}  // namespace kv_int4::detail
