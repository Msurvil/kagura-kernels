// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace sparse::detail {
namespace {

float reduce8(__m256 s) noexcept {
    const auto halves = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    const auto pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

// Each 128-bit half holds the four partial sums of a single output row.
__m128 reduce_rows(__m256 top, __m256 bottom) noexcept {
    const auto pairs = _mm256_hadd_ps(top, bottom);
    const auto rows = _mm_hadd_ps(_mm256_castps256_ps128(pairs), _mm256_extractf128_ps(pairs, 1));
    return _mm_shuffle_ps(rows, rows, _MM_SHUFFLE(3, 1, 2, 0));
}

__m128i lanes(std::size_t remaining) noexcept {
    return _mm_cmpgt_epi32(_mm_set1_epi32(static_cast<int>(remaining)), _mm_setr_epi32(0, 1, 2, 3));
}

__m256 repeat_four(const float* x, std::size_t remaining) noexcept {
    const auto v = remaining >= 4 ? _mm_loadu_ps(x) : _mm_maskload_ps(x, lanes(remaining));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(v), v, 1);
}

// Two YMM accumulators per vector. Limit each tile to four vectors so the
// accumulators and both halves of the current block fit in the register file.
template<std::size_t Count>
void bsr_tile(const Bsr4x4& a, const float* x, float* y, float alpha, float beta) noexcept {
    const auto ptr = a.row_ptr();
    const auto idx = a.col_idx();
    const auto val = a.values();
    for (std::size_t r = 0; r < a.rows(); r += 4) {
        __m256 top[Count]{};
        __m256 bottom[Count]{};
        for (auto p = ptr[r / 4]; p < ptr[r / 4 + 1]; ++p) {
            const auto c = 4 * static_cast<std::size_t>(idx[p]);
            const auto lo = _mm256_loadu_ps(val.data() + 16 * p);
            const auto hi = _mm256_loadu_ps(val.data() + 16 * p + 8);
            for (std::size_t b = 0; b < Count; ++b) {
                const auto v = repeat_four(x + b * a.cols() + c, a.cols() - c);
                top[b] = _mm256_fmadd_ps(lo, v, top[b]);
                bottom[b] = _mm256_fmadd_ps(hi, v, bottom[b]);
            }
        }
        const bool full = a.rows() - r >= 4;
        const auto mask = lanes(a.rows() - r);
        for (std::size_t b = 0; b < Count; ++b) {
            auto* out = y + b * a.rows() + r;
            const auto dots = reduce_rows(top[b], bottom[b]);
            __m128 result;
            if (beta == 0) {
                result = _mm_mul_ps(_mm_set1_ps(alpha), dots);
            } else {
                const auto old = full ? _mm_loadu_ps(out) : _mm_maskload_ps(out, mask);
                result = _mm_fmadd_ps(_mm_set1_ps(alpha), dots, _mm_mul_ps(_mm_set1_ps(beta), old));
            }
            if (full) _mm_storeu_ps(out, result);
            else _mm_maskstore_ps(out, mask, result);
        }
    }
}

} // namespace

void csr_avx2(const Csr& a, const float* x, float* y, float alpha, float beta) noexcept {
    const auto ptr = a.row_ptr();
    const auto idx = a.col_idx();
    const auto val = a.values();
    for (std::size_t r = 0; r < a.rows(); ++r) {
        auto p = ptr[r];
        const auto end = ptr[r + 1];
        float dot = 0;
        if (end - p >= 8) {
            auto sum = _mm256_setzero_ps();
            do {
                const auto indices = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx.data() + p));
                const auto v = _mm256_i32gather_ps(x, indices, 4);
                sum = _mm256_fmadd_ps(_mm256_loadu_ps(val.data() + p), v, sum);
                p += 8;
            } while (end - p >= 8);
            dot = reduce8(sum);
        }
        for (; p < end; ++p) dot = std::fma(val[p], x[idx[p]], dot);
        y[r] = combine(dot, alpha, beta, y + r);
    }
}

void bsr_avx2(const Bsr4x4& a, std::size_t m, const float* x, float* y,
              float alpha, float beta) noexcept {
    if (m > 4) {
        bsr_tile<4>(a, x, y, alpha, beta);
        x += 4 * a.cols();
        y += 4 * a.rows();
        m -= 4;
    }
    switch (m) {
    case 1: return bsr_tile<1>(a, x, y, alpha, beta);
    case 2: return bsr_tile<2>(a, x, y, alpha, beta);
    case 3: return bsr_tile<3>(a, x, y, alpha, beta);
    case 4: return bsr_tile<4>(a, x, y, alpha, beta);
    }
}

} // namespace sparse::detail
