// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <cstring>
#include <immintrin.h>

namespace sparse24::detail {

bool valid_pairs_avx2(const uint8_t* meta, size_t bytes) noexcept {
    // PSHUFB maps each valid nibble (4, 8, 9, C, D, E) to zero.
    const auto invalid = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(1,1,1,1,0,1,1,1,0,0,1,1,0,0,0,1));
    const auto mask = _mm256_set1_epi8(15);
    while (bytes >= 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(meta));
        const auto lo = _mm256_shuffle_epi8(invalid, _mm256_and_si256(v, mask));
        const auto hi = _mm256_shuffle_epi8(invalid, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask));
        const auto bad = _mm256_or_si256(lo, hi);
        if (!_mm256_testz_si256(bad, bad)) return false;
        bytes -= 32;
        meta += 32;
    }
    for (size_t i = 0; i < bytes; ++i)
        if (!valid_pair(meta[i])) return false;
    return true;
}

// Expand one little-endian word to eight indices. VPERMILPS consumes only
// bits 0..1 of each lane, so GEMV can skip masking off neighboring nibbles.
static inline __m256i unpack(const uint8_t* meta) noexcept {
    int word;
    std::memcpy(&word, meta, sizeof(word));
    return _mm256_srlv_epi32(_mm256_set1_epi32(word), _mm256_setr_epi32(0,4,8,12,16,20,24,28));
}

static inline void pack(uint8_t* meta, __m256i indices) noexcept {
    const auto v = _mm256_sllv_epi32(indices, _mm256_setr_epi32(0,4,8,12,16,20,24,28));
    auto word = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    word = _mm_or_si128(word, _mm_srli_si128(word, 8));
    word = _mm_or_si128(word, _mm_srli_si128(word, 4));
    const int bits = _mm_cvtsi128_si32(word);
    std::memcpy(meta, &bits, sizeof(bits));
}

template<class T>
static inline __m128i load4(const T* p) noexcept {
    if constexpr (sizeof(T) == 4)
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    else
        return _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}

template<class T>
static inline void store4(T* p, __m128i v) noexcept {
    if constexpr (sizeof(T) == 4)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    else
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm_packus_epi32(v, v));
}

template<class T>
static inline __m256i load8(const T* p) noexcept {
    if constexpr (sizeof(T) == 4)
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    else
        return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

template<class T>
static inline void store8(T* p, __m256i v) noexcept {
    if constexpr (sizeof(T) == 4)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    else
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p),
                         _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

// Two independent 4x4 transposes, one per 128-bit half.
static inline void transpose(__m256i (&v)[4]) noexcept {
    const auto a = _mm256_unpacklo_epi32(v[0], v[1]);
    const auto b = _mm256_unpackhi_epi32(v[0], v[1]);
    const auto c = _mm256_unpacklo_epi32(v[2], v[3]);
    const auto d = _mm256_unpackhi_epi32(v[2], v[3]);
    v[0] = _mm256_unpacklo_epi64(a, c);
    v[1] = _mm256_unpackhi_epi64(a, c);
    v[2] = _mm256_unpacklo_epi64(b, d);
    v[3] = _mm256_unpackhi_epi64(b, d);
}

template<class T>
void compress_avx2(Shape s, const T* dense, T* w, uint8_t* meta) noexcept {
    const auto mask = _mm256_set1_epi32(sizeof(T) == 4 ? 0x7fffffff : 0x7fff);
    for (; s.rows >= tile; s.rows -= tile, dense += tile * s.cols) {
        for (size_t k = 0; k < s.cols; k += 4, w += 16, meta += 4) {
            __m256i v[4];
            for (size_t r = 0; r < 4; ++r) {
                const T* p = dense + r * s.cols + k;
                v[r] = _mm256_set_m128i(load4(p + 4 * s.cols), load4(p));
            }
            transpose(v);
            const auto a = _mm256_and_si256(v[0], mask);
            const auto b = _mm256_and_si256(v[1], mask);
            const auto c = _mm256_and_si256(v[2], mask);
            const auto d = _mm256_and_si256(v[3], mask);

            // Keep the winner of each pair unless both winners come from
            // the same half. Ties between halves always go to columns 0,1.
            const auto mixed_or_right = _mm256_cmpgt_epi32(_mm256_max_epi32(c, d),
                                                            _mm256_min_epi32(a, b));
            const auto right = _mm256_cmpgt_epi32(_mm256_min_epi32(c, d), _mm256_max_epi32(a, b));
            const auto odd0 = _mm256_cmpgt_epi32(b, a);
            const auto odd1 = _mm256_cmpgt_epi32(d, c);
            auto first = _mm256_blendv_epi8(v[0], v[1], _mm256_and_si256(odd0, mixed_or_right));
            first = _mm256_blendv_epi8(first, v[2], right);
            auto second = _mm256_blendv_epi8(v[2], v[3], _mm256_or_si256(odd1, right));
            second = _mm256_blendv_epi8(v[1], second, mixed_or_right);
            store8(w, first);
            store8(w + tile, second);

            auto code = _mm256_or_si256(_mm256_set1_epi32(8),
                _mm256_or_si256(_mm256_and_si256(odd0, _mm256_set1_epi32(1)),
                                _mm256_and_si256(odd1, _mm256_set1_epi32(4))));
            code = _mm256_blendv_epi8(_mm256_set1_epi32(4), code, mixed_or_right);
            pack(meta, _mm256_blendv_epi8(code, _mm256_set1_epi32(14), right));
        }
    }
    if (s.rows) compress_scalar(s, dense, w, meta);
}

template<class T>
void decompress_avx2(Shape s, const T* w, const uint8_t* meta, T* dense) noexcept {
    const auto mask = _mm256_set1_epi32(3);
    for (; s.rows >= tile; s.rows -= tile, dense += tile * s.cols) {
        for (size_t k = 0; k < s.cols; k += 4, w += 16, meta += 4) {
            const auto indices = unpack(meta);
            const auto i0 = _mm256_and_si256(indices, mask);
            const auto i1 = _mm256_and_si256(_mm256_srli_epi32(indices, 2), mask);
            const auto a = load8(w), b = load8(w + tile);
            __m256i v[4];
            for (int c = 0; c < 4; ++c) {
                const auto col = _mm256_set1_epi32(c);
                v[c] = _mm256_or_si256(_mm256_and_si256(a, _mm256_cmpeq_epi32(i0, col)),
                                       _mm256_and_si256(b, _mm256_cmpeq_epi32(i1, col)));
            }
            transpose(v);
            for (size_t r = 0; r < 4; ++r) {
                T* p = dense + r * s.cols + k;
                store4(p, _mm256_castsi256_si128(v[r]));
                store4(p + 4 * s.cols, _mm256_extracti128_si256(v[r], 1));
            }
        }
    }
    if (s.rows) decompress_scalar(s, w, meta, dense);
}

template void compress_avx2(Shape, const float*, float*, uint8_t*) noexcept;
template void compress_avx2(Shape, const uint16_t*, uint16_t*, uint8_t*) noexcept;
template void decompress_avx2(Shape, const float*, const uint8_t*, float*) noexcept;
template void decompress_avx2(Shape, const uint16_t*, const uint8_t*, uint16_t*) noexcept;

// One vector lane per output row keeps FMAs in column order. Interleave
// independent tiles for small M to hide the accumulator latency.
template<size_t M, size_t Blocks>
static inline void kernel(Shape s, const float* weights, const uint8_t* meta,
                          const float* x, float* y, size_t row) noexcept {
    __m256 sums[Blocks][M]{};
    for (size_t k = 0; k < s.cols; k += 4) {
        for (size_t t = 0; t < Blocks; ++t) {
            const size_t offset = (row / tile + t) * s.cols + k;
            const auto i0 = unpack(meta + offset);
            const auto i1 = _mm256_srli_epi32(i0, 2);
            const auto a = _mm256_loadu_ps(weights + 4 * offset);
            const auto b = _mm256_loadu_ps(weights + 4 * offset + tile);
            for (size_t j = 0; j < M; ++j) {
                const auto v = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x + j * s.cols + k));
                auto acc = _mm256_fmadd_ps(a, _mm256_permutevar_ps(v, i0), sums[t][j]);
                sums[t][j] = _mm256_fmadd_ps(b, _mm256_permutevar_ps(v, i1), acc);
            }
        }
    }
    const auto zero = _mm256_setzero_ps();
    for (size_t t = 0; t < Blocks; ++t) {
        for (size_t j = 0; j < M; ++j) {
            const auto sum = sums[t][j];
            _mm256_storeu_ps(y + j * s.rows + row + tile * t,
                             _mm256_andnot_ps(_mm256_cmp_ps(sum, zero, _CMP_EQ_OQ), sum));
        }
    }
}

template<size_t M>
static void gemv(Shape s, const float* w, const uint8_t* meta, const float* x, float* y) noexcept {
    constexpr size_t blocks = M == 1 ? 4 : M <= 3 ? 2 : 1;
    size_t row = 0;
    for (; row + blocks * tile <= s.rows; row += blocks * tile)
        kernel<M, blocks>(s, w, meta, x, y, row);
    for (; row + tile <= s.rows; row += tile)
        kernel<M, 1>(s, w, meta, x, y, row);
    if (row != s.rows) gemv_scalar(s, M, w, meta, x, y, row);
}

void gemv_avx2(Shape s, size_t m, const float* w, const uint8_t* meta,
               const float* x, float* y) noexcept {
    static constexpr decltype(&gemv<1>) dispatch[] = {
        gemv<1>, gemv<2>, gemv<3>, gemv<4>, gemv<5>, gemv<6>, gemv<7>, gemv<8>
    };
    dispatch[m - 1](s, w, meta, x, y);
}

} // namespace sparse24::detail
