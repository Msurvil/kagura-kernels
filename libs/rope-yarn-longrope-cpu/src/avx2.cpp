// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>
#include <cstring>
#include <type_traits>

namespace rope::detail {
namespace {

template <class T>
inline __m256 load8(const T* src) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return _mm256_loadu_ps(src);
    } else {
        __m128i packed;
        std::memcpy(&packed, src, sizeof(packed));
        if constexpr (std::is_same_v<T, fp16>) {
            return _mm256_cvtph_ps(packed);
        } else {
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
        }
    }
}

inline __m128i pack_bf16(__m256 value) noexcept {
    const auto bits = _mm256_castps_si256(value);
    const auto upper = _mm256_srli_epi32(bits, 16);
    const auto odd = _mm256_and_si256(upper, _mm256_set1_epi32(1));
    const auto bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    // A NaN with payload confined to the low bits must not round to infinity.
    const auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    const auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
    const auto quiet = _mm256_or_si256(upper, _mm256_set1_epi32(0x40));
    const auto result = _mm256_blendv_epi8(rounded, quiet, nan);
    return _mm_packus_epi32(_mm256_castsi256_si128(result), _mm256_extracti128_si256(result, 1));
}

template <class T>
inline void store8(T* dst, __m256 value) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        _mm256_storeu_ps(dst, value);
    } else {
        __m128i packed;
        if constexpr (std::is_same_v<T, fp16>) {
            packed = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        } else {
            packed = pack_bf16(value);
        }
        std::memcpy(static_cast<void*>(dst), &packed, sizeof(packed));
    }
}

// The lane-local GPT-J shuffles produce pair order 0,1,4,5 | 2,3,6,7.
// Match the trig vectors to that order so unpack alone restores the layout.
inline __m256 shuffle_coefficients(__m256 v) noexcept {
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), _MM_SHUFFLE(3, 1, 2, 0)));
}

template <class T, Layout layout>
void vector_pairs(T* data, std::size_t pairs, std::size_t count,
                  const float* cos, const float* sin) noexcept {
    constexpr std::size_t stride = layout == Layout::NeoX ? 1 : 2;
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        T* const x = data + i * stride;
        T* const y = x + (layout == Layout::NeoX ? pairs : 8);
        __m256 a = load8(x);
        __m256 b = load8(y);
        __m256 c = _mm256_loadu_ps(cos + i);
        __m256 s = _mm256_loadu_ps(sin + i);
        if constexpr (layout == Layout::GPTJ) {
            const auto even = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
            b = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
            a = even;
            c = shuffle_coefficients(c);
            s = shuffle_coefficients(s);
        }

        const auto u = _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s));
        const auto v = _mm256_fmadd_ps(b, c, _mm256_mul_ps(a, s));
        if constexpr (layout == Layout::NeoX) {
            store8(x, u);
            store8(y, v);
        } else {
            store8(x, _mm256_unpacklo_ps(u, v));
            store8(y, _mm256_unpackhi_ps(u, v));
        }
    }
    if (i < count) {
        scalar_pairs<T, layout>(data + i * stride, pairs, count - i, cos + i, sin + i);
    }
}

} // namespace

template <class T>
void run_avx2(T* data, const Job& job) {
    if (job.layout == Layout::NeoX) {
        traverse<T, Layout::NeoX>(data, job, vector_pairs<T, Layout::NeoX>);
    } else {
        traverse<T, Layout::GPTJ>(data, job, vector_pairs<T, Layout::GPTJ>);
    }
}

template void run_avx2(float*, const Job&);
template void run_avx2(fp16*, const Job&);
template void run_avx2(bf16*, const Job&);

} // namespace rope::detail
