// SPDX-License-Identifier: MIT
#pragma once
#include "kernels.hpp"
#include <immintrin.h>

namespace dspark::detail {
namespace {
inline float horizontal_sum(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55)));
}

inline __m256i load_bytes(const std::int8_t* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

inline __m256i unpack(const IQGroup& g) noexcept {
    const auto entry = [&g](unsigned i) {
        return std::bit_cast<std::int64_t>(grid[index(g, i)]);
    };
    auto v = _mm256_set_epi64x(entry(3), entry(2), entry(1), entry(0));
    return _mm256_add_epi8(v, _mm256_set1_epi8(static_cast<char>(shift(g))));
}

template<std::size_t Rows, class Dot>
inline void q8_rows(const Matrix& w, const Activations& x, float* out, std::size_t row, Dot dot) {
    __m256 sums[Rows]{};
    const auto stride = w.cols / block;
    const auto* bytes = w.q8.data() + row * w.cols;
    const auto* scales = w.scales.data() + row * stride;
    for (std::size_t i = 0; i < stride; ++i) {
        const __m256i signed_x = load_bytes(x.q8.data() + i * block);
        const __m256i abs_x = _mm256_abs_epi8(signed_x);
        const __m256 x_scale = _mm256_set1_ps(x.scales[i]);
        for (std::size_t r = 0; r < Rows; ++r) {
            const auto offset = r * stride + i;
            const __m256i weights = load_bytes(bytes + offset * block);
            const __m256i products = dot(abs_x, _mm256_sign_epi8(weights, signed_x));
            const __m256 scale = _mm256_mul_ps(x_scale, _mm256_set1_ps(scales[offset]));
            sums[r] = _mm256_add_ps(sums[r], _mm256_mul_ps(_mm256_cvtepi32_ps(products), scale));
        }
    }
    for (std::size_t r = 0; r < Rows; ++r) out[row + r] = horizontal_sum(sums[r]);
}

template<class Dot>
void project(const Matrix& w, const Activations& x, float* out, std::size_t start,
             std::size_t end, Dot dot) {
    if (w.format == Format::q8_0) {
        for (; start + 4 <= end; start += 4) q8_rows<4>(w, x, out, start, dot);
        for (; start < end; ++start) q8_rows<1>(w, x, out, start, dot);
        return;
    }
    for (auto row = start; row < end; ++row) {
        auto sum = _mm256_setzero_ps();
        if (w.format == Format::bf16) {
            const auto* weights = w.bf.data() + row * w.cols;
            for (std::size_t i = 0; i < w.cols; i += 8) {
                const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + i));
                const auto bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
                const auto v = _mm256_mul_ps(_mm256_castsi256_ps(bits), _mm256_loadu_ps(x.fp + i));
                sum = _mm256_add_ps(sum, v);
            }
        } else {
            const auto* weights = w.iq.data() + row * (w.cols / superblock);
            for (std::size_t s = 0; s < w.cols / superblock; ++s) {
                const auto& b = weights[s];
                const float d = expand_scale(b.scale);
                for (unsigned j = 0; j < 8; ++j) {
                    const auto& g = b.group[j];
                    const auto i = s * 8 + j;
                    const auto a = load_bytes(x.q8.data() + i * block);
                    const auto p = dot(_mm256_abs_epi8(a), _mm256_sign_epi8(unpack(g), a));
                    const auto scale = _mm256_set1_ps(d * factor(g) * x.scales[i]);
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_cvtepi32_ps(p), scale));
                }
            }
        }
        out[row] = horizontal_sum(sum);
    }
}
} // namespace
} // namespace dspark::detail
