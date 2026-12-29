// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <immintrin.h>

namespace nvfp4::detail {
namespace {

inline __m256i abs_bits(__m256 v) noexcept {
    return _mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(0x7fffffff));
}

inline float reduce_max(__m256i v) noexcept {
    __m128i a = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_max_epi32(a, _mm_srli_si128(a, 8));
    a = _mm_max_epi32(a, _mm_srli_si128(a, 4));
    return _mm_cvtss_f32(_mm_castsi128_ps(a));
}

float amax(std::span<const float> src) noexcept {
    // Integer max preserves nonfinite inputs for validation, including NaNs.
    __m256i lo = _mm256_setzero_si256();
    __m256i hi = _mm256_setzero_si256();
    for (std::size_t i = 0; i < src.size(); i += block_size) {
        lo = _mm256_max_epi32(lo, abs_bits(_mm256_loadu_ps(src.data() + i)));
        hi = _mm256_max_epi32(hi, abs_bits(_mm256_loadu_ps(src.data() + i + 8)));
    }
    return reduce_max(_mm256_max_epi32(lo, hi));
}

inline __m256i encode(__m256 v, __m256 scale) noexcept {
    const __m256 a = _mm256_div_ps(_mm256_castsi256_ps(abs_bits(v)), scale);
    // E2M1 indices increase by 2, 1, then 1/2 per unit across the three
    // segments. Each offset is even, so round each slope before adding
    // the offset to avoid double rounding near a midpoint.
    const __m256i small = _mm256_cvtps_epi32(_mm256_add_ps(a, a));
    const __m256i medium = _mm256_add_epi32(_mm256_cvtps_epi32(a), _mm256_set1_epi32(2));
    const __m256 half = _mm256_mul_ps(a, _mm256_set1_ps(.5f));
    const __m256i large = _mm256_add_epi32(_mm256_cvtps_epi32(half), _mm256_set1_epi32(4));
    const __m256i mag = _mm256_min_epi32(_mm256_min_epi32(small, medium),
                                         _mm256_min_epi32(large, _mm256_set1_epi32(7)));
    const __m256i sign = _mm256_srli_epi32(_mm256_castps_si256(v), 28);
    return _mm256_or_si256(mag, _mm256_and_si256(sign, _mm256_set1_epi32(8)));
}

inline void pack(std::uint8_t* dst, __m256i lo, __m256i hi) noexcept {
    // Undo the lane-local pack order, then form even + 16 * odd.
    const __m256i codes = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xd8);
    const __m256i pairs = _mm256_madd_epi16(codes, _mm256_set1_epi32(0x00100001));
    const __m128i words = _mm_packus_epi32(_mm256_castsi256_si128(pairs),
                                           _mm256_extracti128_si256(pairs, 1));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), _mm_packus_epi16(words, words));
}

void quantize(std::span<const float> src, float global, std::span<BlockNVFP4> dst) noexcept {
    const float six_global = global * 6.f;
    for (auto& b : dst) {
        const __m256 lo = _mm256_loadu_ps(src.data());
        const __m256 hi = _mm256_loadu_ps(src.data() + 8);
        const float peak = reduce_max(_mm256_max_epi32(abs_bits(lo), abs_bits(hi)));
        b.scale_e4m3 = local_scale(peak, six_global);
        const float scale = global * fp8[b.scale_e4m3];
        const auto divisor = _mm256_set1_ps(scale == 0.f ? 1.f : scale);
        pack(b.qs, encode(lo, divisor), encode(hi, divisor));
        src = src.subspan(block_size);
    }
}

struct Weights {
    __m256 lo;
    __m256 hi;
};

inline __m256 unpack8(__m128i bytes, __m256 scale) noexcept {
    const __m256i indices = _mm256_cvtepu8_epi32(bytes);
    // VPERMPS selects by the low three bits. Move bit 3 to the float sign.
    const __m256 mag = _mm256_permutevar8x32_ps(_mm256_loadu_ps(fp4), indices);
    const __m256i signs = _mm256_and_si256(indices, _mm256_set1_epi32(8));
    const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(signs, 28));
    return _mm256_mul_ps(scale, _mm256_xor_ps(mag, sign));
}

inline Weights decode(const BlockNVFP4& b, float global) noexcept {
    const __m256 scale = _mm256_set1_ps(global * fp8[b.scale_e4m3]);
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b.qs));
    // unpack8 consumes only the low four bits of each interleaved byte.
    const auto indices = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    return {unpack8(indices, scale), unpack8(_mm_srli_si128(indices, 8), scale)};
}

void dequantize(std::span<const BlockNVFP4> src, float global, std::span<float> dst) noexcept {
    for (const auto& b : src) {
        const auto w = decode(b, global);
        _mm256_storeu_ps(dst.data(), w.lo);
        _mm256_storeu_ps(dst.data() + 8, w.hi);
        dst = dst.subspan(block_size);
    }
}

inline float reduce_sum(__m256 v) noexcept {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, _MM_SHUFFLE(1, 1, 1, 1))));
}

// Two independent FMA chains per vector, with one shared weight decode for
// up to four vectors. The compile-time tile width keeps all sums in registers.
template<int Width>
inline void tile(std::span<const BlockNVFP4> row, float global, const float* x,
                 std::size_t x_stride, float* y, std::size_t y_stride) noexcept {
    __m256 lo[Width]{};
    __m256 hi[Width]{};
    for (const auto& b : row) {
        const auto w = decode(b, global);
        for (int i = 0; i < Width; ++i) {
            const float* xi = x + static_cast<std::size_t>(i) * x_stride;
            lo[i] = _mm256_fmadd_ps(w.lo, _mm256_loadu_ps(xi), lo[i]);
            hi[i] = _mm256_fmadd_ps(w.hi, _mm256_loadu_ps(xi + 8), hi[i]);
        }
        x += block_size;
    }
    for (int i = 0; i < Width; ++i) {
        y[static_cast<std::size_t>(i) * y_stride] = reduce_sum(_mm256_add_ps(lo[i], hi[i]));
    }
}

float dot(std::span<const BlockNVFP4> row, float global, const float* x) noexcept {
    float result;
    tile<1>(row, global, x, 0, &result, 0);
    return result;
}

void gemv(MatrixViewNVFP4 w, const float* x, float* y, std::size_t m) noexcept {
    const auto stride = w.cols / block_size;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto row = w.blocks.subspan(r * stride, stride);
        std::size_t i = 0;
        for (; i + 4 <= m; i += 4) {
            tile<4>(row, w.global_scale, x + i * w.cols, w.cols, y + r + i * w.rows, w.rows);
        }
        if (i == m) continue;
        const float* tail_x = x + i * w.cols;
        float* tail_y = y + r + i * w.rows;
        switch (m - i) {
        case 3: tile<3>(row, w.global_scale, tail_x, w.cols, tail_y, w.rows); break;
        case 2: tile<2>(row, w.global_scale, tail_x, w.cols, tail_y, w.rows); break;
        case 1: tile<1>(row, w.global_scale, tail_x, w.cols, tail_y, w.rows); break;
        }
    }
}

}  // namespace

constinit const Kernels avx2{amax, quantize, dequantize, dot, gemv};

}  // namespace nvfp4::detail
