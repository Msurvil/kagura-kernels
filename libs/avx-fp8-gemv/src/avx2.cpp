// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <immintrin.h>

namespace avx_fp8::detail {
namespace {

struct Pair {
    __m256 lo, hi;
};

inline Pair unpack16(const std::uint8_t* src) noexcept {
    // Construct the high 16 bits of each binary32. The low 16 bits are
    // always zero, so all special-case handling runs on 16 lanes at once.
    const __m256i bytes = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
    const __m256i mag = _mm256_and_si256(bytes, _mm256_set1_epi16(127));
    const __m256i sign = _mm256_slli_epi16(_mm256_xor_si256(bytes, mag), 8);
    const __m256i normal = _mm256_add_epi16(_mm256_slli_epi16(mag, 4),
                                            _mm256_set1_epi16(120 << 7));

    // For e=0, pick both bytes of (m * 2^-9) from a lane-local table.
    const __m256i tiny = _mm256_broadcastsi128_si256(_mm_setr_epi16(
        0, 0x3b00, 0x3b80, 0x3bc0, 0x3c00, 0x3c20, 0x3c40, 0x3c60));
    const __m256i indices = _mm256_add_epi16(_mm256_mullo_epi16(mag, _mm256_set1_epi16(0x202)),
                                             _mm256_set1_epi16(0x100));
    const __m256i sub = _mm256_shuffle_epi8(tiny, indices);
    const __m256i small = _mm256_cmpgt_epi16(_mm256_set1_epi16(8), mag);
    const __m256i nan = _mm256_cmpeq_epi16(mag, _mm256_set1_epi16(127));
    __m256i high = _mm256_blendv_epi8(normal, sub, small);
    high = _mm256_blendv_epi8(high, _mm256_set1_epi16(0x7fc0), nan);
    high = _mm256_or_si256(high, sign);
    // Order the 64-bit groups for lane-local interleaving.
    high = _mm256_permute4x64_epi64(high, _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i zero = _mm256_setzero_si256();
    return {_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, high)),
            _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, high))};
}

inline float reduce(__m256 v) noexcept {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55)));
}

template<unsigned M>
void kernel(const MatrixViewFP8& w, const float* x, float* y) noexcept {
    const auto stride = ceil_div(w.cols, w.block_cols);
    const std::size_t full = w.cols - w.cols % 16;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const float* scales = w.scales.data() + (r / w.block_rows) * stride;
        const auto* row = w.weights.data() + r * w.cols;
        __m256 acc[M]{};
        __m256 second[M]{};
        // Scale each weight once for the batch and reduce only at row end.
        std::size_t block = 0;
        for (std::size_t col = 0; col < full;) {
            const auto end = col + std::min(w.block_cols, full - col);
            const float scale = scales[block++];
            if (scale != 0) {
                const __m256 factor = _mm256_set1_ps(scale);
                for (auto k = col; k < end; k += 16) {
                    const auto weights = unpack16(row + k);
                    const __m256 lo = _mm256_mul_ps(weights.lo, factor);
                    const __m256 hi = _mm256_mul_ps(weights.hi, factor);
                    for (unsigned b = 0; b < M; ++b) {
                        const float* in = x + b * w.cols + k;
                        acc[b] = _mm256_fmadd_ps(lo, _mm256_loadu_ps(in), acc[b]);
                        auto& dest = M <= 2 ? second[b] : acc[b];
                        dest = _mm256_fmadd_ps(hi, _mm256_loadu_ps(in + 8), dest);
                    }
                }
            }
            col = end;
        }
        // Square block widths are multiples of 16. Only the final block can have a tail.
        const float tail_scale = full == w.cols ? 0 : scales[stride - 1];
        for (unsigned b = 0; b < M; ++b) {
            if constexpr (M <= 2) acc[b] = _mm256_add_ps(acc[b], second[b]);
            float dot = reduce(acc[b]);
            if (tail_scale != 0) {
                for (auto k = full; k < w.cols; ++k)
                    dot += (lut.values[row[k]] * tail_scale) * x[b * w.cols + k];
            }
            y[b * w.rows + r] = dot;
        }
    }
}

} // namespace

void decode_avx2(const std::uint8_t* codes, float* values, std::size_t count) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        auto pair = unpack16(codes + i);
        _mm256_storeu_ps(values + i, pair.lo);
        _mm256_storeu_ps(values + i + 8, pair.hi);
    }
    for (; i < count; ++i) values[i] = lut.values[codes[i]];
}

void gemv_avx2(const MatrixViewFP8& w, const float* x, float* y, std::size_t m) noexcept {
    // Bound register pressure to eight live dot products.
    using Kernel = void (*)(const MatrixViewFP8&, const float*, float*) noexcept;
    static constexpr Kernel kernels[] = {kernel<1>, kernel<2>, kernel<3>, kernel<4>,
                                          kernel<5>, kernel<6>, kernel<7>, kernel<8>};
    if (m > 8) {
        kernel<8>(w, x, y);
        m -= 8;
        x += 8 * w.cols;
        y += 8 * w.rows;
    }
    kernels[m - 1](w, x, y);
}

} // namespace avx_fp8::detail
