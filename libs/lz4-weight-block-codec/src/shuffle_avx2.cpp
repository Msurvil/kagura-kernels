// SPDX-License-Identifier: MIT
#include "shuffle_internal.hpp"

#include <immintrin.h>

namespace lz4_weight::detail {
namespace {

__m256i load(const std::uint8_t* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

void store(std::uint8_t* p, __m256i x) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), x);
}

// AVX2 packs and unpacks within 128-bit lanes. Exchange the inner two
// 64-bit groups to put both halves of a 32-element plane in linear order.
__m256i reorder_pairs(__m256i x) noexcept {
    return _mm256_permute4x64_epi64(x, 0xd8);
}

void split2(const std::uint8_t* src, std::uint8_t* dst, std::size_t n) noexcept {
    const auto a = load(src);
    const auto b = load(src + 32);
    const auto mask = _mm256_set1_epi16(255);
    const auto lo = _mm256_packus_epi16(_mm256_and_si256(a, mask), _mm256_and_si256(b, mask));
    const auto hi = _mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8));
    store(dst, reorder_pairs(lo));
    store(dst + n, reorder_pairs(hi));
}

void merge2(const std::uint8_t* src, std::uint8_t* dst, std::size_t n) noexcept {
    const auto lo = reorder_pairs(load(src));
    const auto hi = reorder_pairs(load(src + n));
    store(dst, _mm256_unpacklo_epi8(lo, hi));
    store(dst + 32, _mm256_unpackhi_epi8(lo, hi));
}

void split_words(__m256i a, __m256i b, std::uint8_t* dst, std::size_t n) noexcept {
    const auto mask = _mm256_set1_epi16(255);
    const auto lo = _mm256_packus_epi16(_mm256_and_si256(a, mask), _mm256_and_si256(b, mask));
    const auto hi = _mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8));
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    store(dst, _mm256_permutevar8x32_epi32(lo, order));
    store(dst + n, _mm256_permutevar8x32_epi32(hi, order));
}

void split4(const std::uint8_t* src, std::uint8_t* dst, std::size_t n) noexcept {
    const auto a = load(src);
    const auto b = load(src + 32);
    const auto c = load(src + 64);
    const auto d = load(src + 96);
    const auto mask = _mm256_set1_epi32(65535);
    // Narrow to two groups of halfwords, then split each into two planes.
    split_words(_mm256_packus_epi32(_mm256_and_si256(a, mask), _mm256_and_si256(b, mask)),
                _mm256_packus_epi32(_mm256_and_si256(c, mask), _mm256_and_si256(d, mask)),
                dst, n);
    split_words(_mm256_packus_epi32(_mm256_srli_epi32(a, 16), _mm256_srli_epi32(b, 16)),
                _mm256_packus_epi32(_mm256_srli_epi32(c, 16), _mm256_srli_epi32(d, 16)),
                dst + 2 * n, n);
}

__m256i prepare_plane(const std::uint8_t* src) noexcept {
    return _mm256_permutevar8x32_epi32(load(src), _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
}

void merge4(const std::uint8_t* src, std::uint8_t* dst, std::size_t n) noexcept {
    const auto a = prepare_plane(src);
    const auto b = prepare_plane(src + n);
    const auto c = prepare_plane(src + 2 * n);
    const auto d = prepare_plane(src + 3 * n);
    const auto ab0 = _mm256_unpacklo_epi8(a, b);
    const auto ab1 = _mm256_unpackhi_epi8(a, b);
    const auto cd0 = _mm256_unpacklo_epi8(c, d);
    const auto cd1 = _mm256_unpackhi_epi8(c, d);
    store(dst, _mm256_unpacklo_epi16(ab0, cd0));
    store(dst + 32, _mm256_unpackhi_epi16(ab0, cd0));
    store(dst + 64, _mm256_unpacklo_epi16(ab1, cd1));
    store(dst + 96, _mm256_unpackhi_epi16(ab1, cd1));
}

template<std::size_t Width, bool Inverse>
void run(Input src, Bytes dst) noexcept {
    const auto n = src.size() / Width;
    for (std::size_t i = 0; i + 32 <= n; i += 32) {
        const auto* in = src.data() + (Inverse ? i : i * Width);
        auto* out = dst.data() + (Inverse ? i * Width : i);
        if constexpr (Width == 2 && !Inverse) split2(in, out, n);
        if constexpr (Width == 2 && Inverse) merge2(in, out, n);
        if constexpr (Width == 4 && !Inverse) split4(in, out, n);
        if constexpr (Width == 4 && Inverse) merge4(in, out, n);
    }
}

} // namespace

void shuffle_avx2(Input src, Bytes dst, std::size_t width, bool inverse) noexcept {
    if (width == 2) {
        if (inverse) run<2, true>(src, dst);
        else run<2, false>(src, dst);
    } else {
        if (inverse) run<4, true>(src, dst);
        else run<4, false>(src, dst);
    }
}

} // namespace lz4_weight::detail
