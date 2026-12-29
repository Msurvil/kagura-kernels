#include "detail.hpp"

#include <immintrin.h>

namespace rope::detail {
namespace {

inline __m256 load8(const float* src) {
    return _mm256_loadu_ps(src);
}

inline void store8(float* dst, __m256 value) {
    _mm256_storeu_ps(dst, value);
}

inline __m256 load8(const BFloat16* src) {
    const auto half = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    const auto wide = _mm256_cvtepu16_epi32(half);
    return _mm256_castsi256_ps(_mm256_slli_epi32(wide, 16));
}

inline void store8(BFloat16* dst, __m256 value) {
    const auto bits = _mm256_castps_si256(value);
    const auto upper = _mm256_srli_epi32(bits, 16);
    const auto odd = _mm256_and_si256(upper, _mm256_set1_epi32(1));
    const auto bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    const auto magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    const auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
    const auto quiet = _mm256_or_si256(upper, _mm256_set1_epi32(0x40));
    const auto result = _mm256_blendv_epi8(rounded, quiet, nan);
    const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(result),
                                         _mm256_extracti128_si256(result, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), packed);
}

// Lane-local shuffles of two interleaved loads produce pair order 0145 2367.
// Permute the coefficients into that order so unpacking restores dense output.
inline __m256 interleaved_order(__m256 x) {
    return _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(x),
                                                        _MM_SHUFFLE(3, 1, 2, 0)));
}

template<bool Split, class T>
void run(const Cache& cache, const Batch& batch, const T* src, T* dst, bool vectorize) {
    const auto end = vectorize ? (cache.config().head_dim / 2 / 8) * 8 : 0;
    for_heads(cache, batch, src, dst, [end](const T* in, T* out, Row row) {
        const auto pairs = row.cos.size();
        for (std::size_t i = 0; i < end; i += 8) {
            auto c = _mm256_load_ps(row.cos.data() + i);
            auto s = _mm256_load_ps(row.sin.data() + i);
            __m256 x, y;
            if constexpr (Split) {
                x = load8(in + i);
                y = load8(in + pairs + i);
            } else {
                const auto lo = load8(in + 2 * i);
                const auto hi = load8(in + 2 * i + 8);
                x = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
                y = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
                c = interleaved_order(c);
                s = interleaved_order(s);
            }

            const auto u = _mm256_fmsub_ps(x, c, _mm256_mul_ps(y, s));
            const auto v = _mm256_fmadd_ps(y, c, _mm256_mul_ps(x, s));
            if constexpr (Split) {
                store8(out + i, u);
                store8(out + pairs + i, v);
            } else {
                store8(out + 2 * i, _mm256_unpacklo_ps(u, v));
                store8(out + 2 * i + 8, _mm256_unpackhi_ps(u, v));
            }
        }
        scalar_pairs<Split>(in, out, row, end);
    });
}

template<class T>
void native(const Cache& cache, const Batch& batch, const T* src, T* dst, bool vectorize) {
    if (batch.layout == Layout::half_split) {
        run<true>(cache, batch, src, dst, vectorize);
    } else {
        run<false>(cache, batch, src, dst, vectorize);
    }
}

} // namespace

void native_rotate(const Cache& cache, const Batch& batch, const float* src, float* dst,
                   bool vectorize) {
    native(cache, batch, src, dst, vectorize);
}

void native_rotate(const Cache& cache, const Batch& batch, const BFloat16* src, BFloat16* dst,
                   bool vectorize) {
    native(cache, batch, src, dst, vectorize);
}

} // namespace rope::detail
