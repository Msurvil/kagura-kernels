// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace tensor_transpose_simd::detail {
namespace {

using std::uint16_t;
using std::uint8_t;

struct Four {
    __m256 a, b, c, d;
};

// Transpose two independent 4x4 squares, one per 128-bit lane.
inline Four transpose_lanes(Four x) noexcept {
    const auto ab0 = _mm256_unpacklo_ps(x.a, x.b);
    const auto ab1 = _mm256_unpackhi_ps(x.a, x.b);
    const auto cd0 = _mm256_unpacklo_ps(x.c, x.d);
    const auto cd1 = _mm256_unpackhi_ps(x.c, x.d);
    return {_mm256_shuffle_ps(ab0, cd0, 0x44), _mm256_shuffle_ps(ab0, cd0, 0xee),
            _mm256_shuffle_ps(ab1, cd1, 0x44), _mm256_shuffle_ps(ab1, cd1, 0xee)};
}

inline Four load_four(const float* p, size_t ld) noexcept {
    return {_mm256_loadu_ps(p), _mm256_loadu_ps(p + ld), _mm256_loadu_ps(p + 2 * ld),
            _mm256_loadu_ps(p + 3 * ld)};
}

inline void store_columns(float* p, size_t ld, __m256 top, __m256 bottom) noexcept {
    _mm256_storeu_ps(p, _mm256_permute2f128_ps(top, bottom, 0x20));
    _mm256_storeu_ps(p + 4 * ld, _mm256_permute2f128_ps(top, bottom, 0x31));
}

inline void square(const float* src, float* dst, size_t s, size_t d) noexcept {
    const Four top = transpose_lanes(load_four(src, s));
    const Four bot = transpose_lanes(load_four(src + 4 * s, s));
    store_columns(dst, d, top.a, bot.a);
    store_columns(dst + d, d, top.b, bot.b);
    store_columns(dst + 2 * d, d, top.c, bot.c);
    store_columns(dst + 3 * d, d, top.d, bot.d);
}

inline __m128i load128(const void* p) noexcept {
    return _mm_loadu_si128(static_cast<const __m128i*>(p));
}

inline void store128(void* p, __m128i x) noexcept {
    _mm_storeu_si128(static_cast<__m128i*>(p), x);
}

inline __m256i load256(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline void store256(void* p, __m256i x) noexcept {
    _mm256_storeu_si256(static_cast<__m256i*>(p), x);
}

struct Eight {
    __m256i v[8];
};

template <int Bits>
inline void zip(__m256i a, __m256i b, __m256i& lo, __m256i& hi) noexcept {
    if constexpr (Bits == 8) {
        lo = _mm256_unpacklo_epi8(a, b);
        hi = _mm256_unpackhi_epi8(a, b);
    } else if constexpr (Bits == 16) {
        lo = _mm256_unpacklo_epi16(a, b);
        hi = _mm256_unpackhi_epi16(a, b);
    } else if constexpr (Bits == 32) {
        lo = _mm256_unpacklo_epi32(a, b);
        hi = _mm256_unpackhi_epi32(a, b);
    } else {
        lo = _mm256_unpacklo_epi64(a, b);
        hi = _mm256_unpackhi_epi64(a, b);
    }
}

// Each stage doubles the number of rows grouped together inside a lane.
template <int Bits>
inline Eight interleave_rows(const Eight& x) noexcept {
    Eight a, b, c;
    zip<Bits>(x.v[0], x.v[1], a.v[0], a.v[1]);
    zip<Bits>(x.v[2], x.v[3], a.v[2], a.v[3]);
    zip<Bits>(x.v[4], x.v[5], a.v[4], a.v[5]);
    zip<Bits>(x.v[6], x.v[7], a.v[6], a.v[7]);

    zip<Bits * 2>(a.v[0], a.v[2], b.v[0], b.v[1]);
    zip<Bits * 2>(a.v[1], a.v[3], b.v[2], b.v[3]);
    zip<Bits * 2>(a.v[4], a.v[6], b.v[4], b.v[5]);
    zip<Bits * 2>(a.v[5], a.v[7], b.v[6], b.v[7]);

    zip<Bits * 4>(b.v[0], b.v[4], c.v[0], c.v[1]);
    zip<Bits * 4>(b.v[1], b.v[5], c.v[2], c.v[3]);
    zip<Bits * 4>(b.v[2], b.v[6], c.v[4], c.v[5]);
    zip<Bits * 4>(b.v[3], b.v[7], c.v[6], c.v[7]);
    return c;
}

inline Eight half_square(const uint16_t* src, size_t s) noexcept {
    Eight x;
    for (size_t i = 0; i < 8; ++i) x.v[i] = load256(src + i * s);
    return interleave_rows<16>(x);
}

inline void square(const uint16_t* src, uint16_t* dst, size_t s, size_t d) noexcept {
    const Eight top = half_square(src, s);
    const Eight bot = half_square(src + 8 * s, s);
    for (size_t j = 0; j < 8; ++j) {
        store256(dst + j * d, _mm256_permute2x128_si256(top.v[j], bot.v[j], 0x20));
        store256(dst + (j + 8) * d, _mm256_permute2x128_si256(top.v[j], bot.v[j], 0x31));
    }
}

inline void square(const uint8_t* src, uint8_t* dst, size_t s, size_t d) noexcept {
    // Upper and lower halves of the square travel in separate lanes.
    Eight rows;
    for (size_t i = 0; i < 8; ++i) {
        const auto lo = _mm256_castsi128_si256(load128(src + i * s));
        rows.v[i] = _mm256_inserti128_si256(lo, load128(src + (i + 8) * s), 1);
    }
    const Eight cols = interleave_rows<8>(rows);
    for (size_t j = 0; j < 8; ++j) {
        // [top0 top1 | bottom0 bottom1] -> [column0 | column1]
        const auto pair = _mm256_permute4x64_epi64(cols.v[j], 0xd8);
        store128(dst + (2 * j) * d, _mm256_castsi256_si128(pair));
        store128(dst + (2 * j + 1) * d, _mm256_extracti128_si256(pair, 1));
    }
}

inline void pack(const float* src, float* dst, size_t ld) noexcept {
    const Four x = transpose_lanes(load_four(src, ld));
    store_columns(dst, 4, x.a, x.b);
    store_columns(dst + 8, 4, x.c, x.d);
}

inline void unpack(const float* src, float* dst, size_t ld) noexcept {
    const Four x = load_four(src, 8);
    const Four rows = transpose_lanes({_mm256_permute2f128_ps(x.a, x.c, 0x20),
                                       _mm256_permute2f128_ps(x.a, x.c, 0x31),
                                       _mm256_permute2f128_ps(x.b, x.d, 0x20),
                                       _mm256_permute2f128_ps(x.b, x.d, 0x31)});
    _mm256_storeu_ps(dst, rows.a);
    _mm256_storeu_ps(dst + ld, rows.b);
    _mm256_storeu_ps(dst + 2 * ld, rows.c);
    _mm256_storeu_ps(dst + 3 * ld, rows.d);
}

inline void pack(const uint16_t* src, uint16_t* dst, size_t ld) noexcept {
    const auto a = load128(src), b = load128(src + ld);
    const auto c = load128(src + 2 * ld), d = load128(src + 3 * ld);
    const auto ab0 = _mm_unpacklo_epi16(a, b), ab1 = _mm_unpackhi_epi16(a, b);
    const auto cd0 = _mm_unpacklo_epi16(c, d), cd1 = _mm_unpackhi_epi16(c, d);
    store128(dst, _mm_unpacklo_epi32(ab0, cd0));
    store128(dst + 8, _mm_unpackhi_epi32(ab0, cd0));
    store128(dst + 16, _mm_unpacklo_epi32(ab1, cd1));
    store128(dst + 24, _mm_unpackhi_epi32(ab1, cd1));
}

inline void unpack(const uint16_t* src, uint16_t* dst, size_t ld) noexcept {
    const auto mask = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
    const auto a = _mm_shuffle_epi8(load128(src), mask);
    const auto b = _mm_shuffle_epi8(load128(src + 8), mask);
    const auto c = _mm_shuffle_epi8(load128(src + 16), mask);
    const auto d = _mm_shuffle_epi8(load128(src + 24), mask);
    const auto ab0 = _mm_unpacklo_epi32(a, b), ab1 = _mm_unpackhi_epi32(a, b);
    const auto cd0 = _mm_unpacklo_epi32(c, d), cd1 = _mm_unpackhi_epi32(c, d);
    store128(dst, _mm_unpacklo_epi64(ab0, cd0));
    store128(dst + ld, _mm_unpackhi_epi64(ab0, cd0));
    store128(dst + 2 * ld, _mm_unpacklo_epi64(ab1, cd1));
    store128(dst + 3 * ld, _mm_unpackhi_epi64(ab1, cd1));
}

inline __m128i load64(const uint8_t* p) noexcept {
    return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
}

inline void store64(uint8_t* p, __m128i x) noexcept {
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), x);
}

inline void pack(const uint8_t* src, uint8_t* dst, size_t ld) noexcept {
    const auto ab = _mm_unpacklo_epi8(load64(src), load64(src + ld));
    const auto cd = _mm_unpacklo_epi8(load64(src + 2 * ld), load64(src + 3 * ld));
    store128(dst, _mm_unpacklo_epi16(ab, cd));
    store128(dst + 16, _mm_unpackhi_epi16(ab, cd));
}

inline void unpack(const uint8_t* src, uint8_t* dst, size_t ld) noexcept {
    const auto mask = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const auto a = _mm_shuffle_epi8(load128(src), mask);
    const auto b = _mm_shuffle_epi8(load128(src + 16), mask);
    const auto ab = _mm_unpacklo_epi32(a, b), cd = _mm_unpackhi_epi32(a, b);
    store64(dst, ab);
    store64(dst + ld, _mm_srli_si128(ab, 8));
    store64(dst + 2 * ld, cd);
    store64(dst + 3 * ld, _mm_srli_si128(cd, 8));
}

template <Element T>
void transpose(const T* src, T* dst, size_t rows, size_t cols, size_t s, size_t d) noexcept {
    constexpr size_t edge = std::same_as<T, float> ? 8 : 16;
    blocked<edge>(src, dst, rows, cols, s, d,
                  [](const T* in, T* out, size_t a, size_t b) { square(in, out, a, b); });
}

template <bool Pack, Element T>
void transform_panels(const T* src, T* dst, size_t rows, size_t k, size_t ld) noexcept {
    panels<Pack>(src, dst, rows, k, ld, [](const T* in, T* out, size_t step) {
        if constexpr (Pack) pack(in, out, step);
        else unpack(in, out, step);
    });
}

} // namespace

constinit const Kernels<float> avx2_f32{transpose, transform_panels<true>, transform_panels<false>};
constinit const Kernels<uint16_t> avx2_u16{transpose, transform_panels<true>, transform_panels<false>};
constinit const Kernels<uint8_t> avx2_u8{transpose, transform_panels<true>, transform_panels<false>};

} // namespace tensor_transpose_simd::detail
