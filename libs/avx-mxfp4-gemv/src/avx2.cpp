// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <immintrin.h>

namespace mxfp4::detail {
namespace {

__m256i encode(__m256i bits, __m256 inverse) noexcept {
    const __m256i sign = _mm256_and_si256(_mm256_srli_epi32(bits, 28), _mm256_set1_epi32(8));
    const __m256i abs_bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    const __m256 v = _mm256_mul_ps(_mm256_castsi256_ps(abs_bits), inverse);
    // Each comparison contributes -1 or 0. Alternating > and >= implements ties to even.
    const auto gt = [v](float x) {
        return _mm256_castps_si256(_mm256_cmp_ps(v, _mm256_set1_ps(x), _CMP_GT_OQ));
    };
    const auto ge = [v](float x) {
        return _mm256_castps_si256(_mm256_cmp_ps(v, _mm256_set1_ps(x), _CMP_GE_OQ));
    };
    const auto a = _mm256_add_epi32(gt(.25f), ge(.75f));
    const auto b = _mm256_add_epi32(gt(1.25f), ge(1.75f));
    const auto c = _mm256_add_epi32(gt(2.5f), ge(3.5f));
    return _mm256_sub_epi32(sign, _mm256_add_epi32(_mm256_add_epi32(a, b),
                                                   _mm256_add_epi32(c, gt(5.f))));
}

void pack(const float* src, BlockMXFP4* dst, std::size_t count) noexcept {
    for (std::size_t b = 0; b < count; ++b, src += block_size) {
        const auto v0 = _mm256_castps_si256(_mm256_loadu_ps(src));
        const auto v1 = _mm256_castps_si256(_mm256_loadu_ps(src + 8));
        const auto v2 = _mm256_castps_si256(_mm256_loadu_ps(src + 16));
        const auto v3 = _mm256_castps_si256(_mm256_loadu_ps(src + 24));
        const auto abs_bits = [](__m256i v) {
            return _mm256_and_si256(v, _mm256_set1_epi32(0x7fffffff));
        };
        const auto a = _mm256_max_epi32(abs_bits(v0), abs_bits(v1));
        const auto c = _mm256_max_epi32(abs_bits(v2), abs_bits(v3));
        const auto peak = _mm256_max_epi32(a, c);
        auto p = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
        p = _mm_max_epi32(p, _mm_srli_si128(p, 8));
        p = _mm_max_epi32(p, _mm_srli_si128(p, 4));

        auto& block = dst[b];
        block.e8m0 = choose_exponent(static_cast<std::uint32_t>(_mm_cvtsi128_si32(p)));
        if (block.e8m0 == 255) {
            block = {255, {}};
            continue;
        }
        const auto inv = _mm256_set1_ps(inverse_scale(block.e8m0));
        const auto lo = _mm256_packs_epi32(encode(v0, inv), encode(v1, inv));
        const auto hi = _mm256_packs_epi32(encode(v2, inv), encode(v3, inv));
        // Undo lane-local packing, then combine adjacent nibbles as lo + 16*hi.
        const auto ordered = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, hi),
                                                         _mm256_setr_epi32(0,4,1,5,2,6,3,7));
        const auto pairs = _mm256_maddubs_epi16(ordered, _mm256_set1_epi16(0x1001));
        const auto bytes = _mm_packus_epi16(_mm256_castsi256_si128(pairs),
                                            _mm256_extracti128_si256(pairs, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(block.qs), bytes);
    }
}

// All E2M1 values fit exactly in the high two bytes of binary32, including -0.
// Replicate each byte table in both 128-bit lanes of VPSHUFB.
template<unsigned Shift>
constexpr auto lut() {
    std::array<std::uint8_t, 32> table{};
    for (std::size_t i = 0; i < table.size(); ++i)
        table[i] = static_cast<std::uint8_t>(std::bit_cast<std::uint32_t>(levels[i % 16]) >> Shift);
    return table;
}

struct Decoded {
    __m256 v0, v1, v2, v3;
};

inline Decoded decode(const BlockMXFP4& block) noexcept {
    static constexpr auto low = lut<16>();
    static constexpr auto high = lut<24>();
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.qs));
    const auto wide = _mm256_cvtepu8_epi16(bytes);
    const auto codes = _mm256_and_si256(_mm256_or_si256(wide, _mm256_slli_epi16(wide, 4)),
                                        _mm256_set1_epi8(15));
    // Arrange groups of four for two stages of lane-local unpacking.
    const auto idx = _mm256_permutevar8x32_epi32(codes, _mm256_setr_epi32(0,2,4,6,1,3,5,7));
    const auto lo = _mm256_shuffle_epi8(_mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(low.data())), idx);
    const auto hi = _mm256_shuffle_epi8(_mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(high.data())), idx);
    const auto first = _mm256_unpacklo_epi8(lo, hi);
    const auto last = _mm256_unpackhi_epi8(lo, hi);
    const auto zero = _mm256_setzero_si256();
    const auto s = _mm256_set1_ps(scale(block.e8m0));
    return {
        _mm256_mul_ps(s, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, first))),
        _mm256_mul_ps(s, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, first))),
        _mm256_mul_ps(s, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, last))),
        _mm256_mul_ps(s, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, last)))
    };
}

void unpack(const BlockMXFP4* src, float* dst, std::size_t count) noexcept {
    for (std::size_t b = 0; b < count; ++b, dst += block_size) {
        const auto w = decode(src[b]);
        _mm256_storeu_ps(dst, w.v0);
        _mm256_storeu_ps(dst + 8, w.v1);
        _mm256_storeu_ps(dst + 16, w.v2);
        _mm256_storeu_ps(dst + 24, w.v3);
    }
}

inline float reduce(__m256 acc) noexcept {
    const auto sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const auto pairs = _mm_add_ps(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehl_ps(pairs, pairs)));
}

template<std::size_t Rows, std::size_t Batch>
inline void tile(const BlockMXFP4* weights, const float* x, float* y,
                 std::size_t rows, std::size_t stride) noexcept {
    __m256 acc[Rows][Batch]{};
    for (std::size_t b = 0; b < stride; ++b) {
        for (std::size_t r = 0; r < Rows; ++r) {
            const auto w = decode(weights[r * stride + b]);
            for (std::size_t j = 0; j < Batch; ++j) {
                const float* p = x + (j * stride + b) * block_size;
                auto a = _mm256_fmadd_ps(w.v0, _mm256_loadu_ps(p), acc[r][j]);
                a = _mm256_fmadd_ps(w.v1, _mm256_loadu_ps(p + 8), a);
                a = _mm256_fmadd_ps(w.v2, _mm256_loadu_ps(p + 16), a);
                acc[r][j] = _mm256_fmadd_ps(w.v3, _mm256_loadu_ps(p + 24), a);
            }
        }
    }
    for (std::size_t r = 0; r < Rows; ++r)
        for (std::size_t j = 0; j < Batch; ++j)
            y[j * rows + r] = reduce(acc[r][j]);
}

template<std::size_t Rows, std::size_t Batch>
void run(const BlockMXFP4* w, const float* x, float* y,
         std::size_t rows, std::size_t stride) noexcept {
    std::size_t r = 0;
    for (; r + Rows <= rows; r += Rows)
        tile<Rows, Batch>(w + r * stride, x, y + r, rows, stride);
    for (; r < rows; ++r)
        tile<1, Batch>(w + r * stride, x, y + r, rows, stride);
}

void gemv(const BlockMXFP4* w, const float* x, float* y, std::size_t rows,
          std::size_t stride, std::size_t m) noexcept {
    // Reuse decoded weights across up to eight vectors. With small batches
    // interleave several rows to keep independent FMA chains in flight.
    while (m >= 8) {
        run<1, 8>(w, x, y, rows, stride);
        x += 8 * stride * block_size;
        y += 8 * rows;
        m -= 8;
    }
    if (m >= 4) {
        run<1, 4>(w, x, y, rows, stride);
        x += 4 * stride * block_size;
        y += 4 * rows;
        m -= 4;
    }
    if (m >= 2) {
        run<2, 2>(w, x, y, rows, stride);
        x += 2 * stride * block_size;
        y += 2 * rows;
        m -= 2;
    }
    if (m == 1) run<4, 1>(w, x, y, rows, stride);
}

}  // namespace

const Kernels avx2{pack, unpack, gemv};

}  // namespace mxfp4::detail
