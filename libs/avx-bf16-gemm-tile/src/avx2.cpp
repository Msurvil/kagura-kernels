// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <new>

namespace avx_bf16::detail {
namespace {

// Each micro-panel is [depth][Width]. Walk the contiguous source dimension
// innermost, including when B is supplied as rows of prefill weights.
template<size_t Width>
void pack(bf16* dst, const bf16* src, size_t ld, bool depth_contiguous,
          size_t width, size_t depth) noexcept {
    for (size_t i = 0; i < width; i += Width, dst += Width * depth) {
        const size_t count = std::min(Width, width - i);
        if (count < Width) std::fill_n(dst, depth * Width, bf16{0});
        if (depth_contiguous) {
            for (size_t r = 0; r < count; ++r) {
                const bf16* row = src + (i + r) * ld;
                for (size_t p = 0; p < depth; ++p)
                    dst[p * Width + r] = row[p];
            }
        } else {
            for (size_t p = 0; p < depth; ++p)
                std::memcpy(dst + p * Width, src + p * ld + i, count * sizeof(bf16));
        }
    }
}

inline __m256 expand8(const bf16* x) noexcept {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

struct Row {
    __m256 lo, hi;

    void init(const float* c, bool first) noexcept {
        lo = first ? _mm256_setzero_ps() : _mm256_loadu_ps(c);
        hi = first ? _mm256_setzero_ps() : _mm256_loadu_ps(c + 8);
    }

    void update(bf16 x, __m256 b0, __m256 b1) noexcept {
        const __m256i word = _mm256_set1_epi16(std::bit_cast<std::int16_t>(x));
        const __m256 a = _mm256_castsi256_ps(_mm256_slli_epi32(word, 16));
        lo = _mm256_fmadd_ps(a, b0, lo);
        hi = _mm256_fmadd_ps(a, b1, hi);
    }

    void store(float* c) const noexcept {
        _mm256_storeu_ps(c, lo);
        _mm256_storeu_ps(c + 8, hi);
    }
};

// Twelve YMM accumulators, two B vectors and one broadcast of A at a time.
// Keep the six rows explicit so the compiler can retain all sums across p.
void kernel(const bf16* a, const bf16* b, size_t depth,
            float* c, size_t ld, bool first) noexcept {
    Row r0, r1, r2, r3, r4, r5;
    r0.init(c, first);
    r1.init(c + ld, first);
    r2.init(c + 2 * ld, first);
    r3.init(c + 3 * ld, first);
    r4.init(c + 4 * ld, first);
    r5.init(c + 5 * ld, first);

    for (size_t p = 0; p < depth; ++p, a += MR, b += NR) {
        const __m256 b0 = expand8(b), b1 = expand8(b + 8);
        r0.update(a[0], b0, b1);
        r1.update(a[1], b0, b1);
        r2.update(a[2], b0, b1);
        r3.update(a[3], b0, b1);
        r4.update(a[4], b0, b1);
        r5.update(a[5], b0, b1);
    }

    r0.store(c);
    r1.store(c + ld);
    r2.store(c + 2 * ld);
    r3.store(c + 3 * ld);
    r4.store(c + 4 * ld);
    r5.store(c + 5 * ld);
}

void tiles(const bf16* a, const bf16* b, float* dst, size_t ld,
           size_t mc, size_t nc, size_t kc, bool first) noexcept {
    for (size_t j = 0; j < nc; j += NR) {
        for (size_t i = 0; i < mc; i += MR) {
            float* tile = dst + i * ld + j;
            if (mc - i >= MR && nc - j >= NR) {
                kernel(a + i * kc, b + j * kc, kc, tile, ld, first);
            } else {
                // Only the packed operands are padded. Never access C's padding.
                alignas(64) float edge[MR * NR]{};
                const size_t rows = std::min(MR, mc - i);
                const size_t cols = std::min(NR, nc - j);
                if (!first) {
                    for (size_t r = 0; r < rows; ++r)
                        std::copy_n(tile + r * ld, cols, edge + r * NR);
                }
                kernel(a + i * kc, b + j * kc, kc, edge, NR, first);
                for (size_t r = 0; r < rows; ++r)
                    std::copy_n(edge + r * NR, cols, tile + r * ld);
            }
        }
    }
}

void finish(const Problem& g, float* c, const float* sums, size_t ld,
            size_t rows, size_t cols) noexcept {
    if (g.beta == 0 && g.alpha == 1) return;
    for (size_t i = 0; i < rows; ++i) {
        float* row = c + i * g.ldc;
        if (g.beta == 0) {
            for (size_t j = 0; j < cols; ++j) row[j] *= g.alpha;
        } else {
            for (size_t j = 0; j < cols; ++j)
                row[j] = std::fma(g.alpha, sums[i * ld + j], g.beta * row[j]);
        }
    }
}

} // namespace

void blocked_gemm(const Problem& g, void* aligned_scratch) noexcept {
    // With beta=0, accumulate directly in C and reuse B across every MC block.
    // Otherwise retain unscaled sums in the second half of B's storage for
    // one MC x (NC/2) block. This preserves the exact scalar reduction order.
    static_assert(MC * sizeof(float) <= KC * sizeof(bf16));
    const bool stage = g.beta != 0;
    const size_t col_block = stage ? NC / 2 : NC;
    const size_t row_group = stage ? MC : g.m;
    auto* raw = static_cast<std::byte*>(aligned_scratch);
    auto* pa = ::new (raw) bf16[MC * KC];
    raw += MC * KC * sizeof(bf16);
    auto* pb = ::new (raw) bf16[KC * col_block];
    raw += KC * col_block * sizeof(bf16);
    float* partial = stage ? ::new (raw) float[MC * col_block] : nullptr;

    for (size_t jc = 0; jc < g.n; jc += col_block) {
        const size_t nc = std::min(col_block, g.n - jc);
        for (size_t base = 0; base < g.m; base += row_group) {
            const size_t rows = std::min(row_group, g.m - base);
            float* c = g.c + base * g.ldc + jc;
            float* sums = stage ? partial : c;
            const size_t ld = stage ? col_block : g.ldc;
            for (size_t pc = 0; pc < g.k; pc += KC) {
                const size_t kc = std::min(KC, g.k - pc);
                const size_t boff = g.trans_b ? jc * g.ldb + pc : pc * g.ldb + jc;
                pack<NR>(pb, g.b + boff, g.ldb, g.trans_b, nc, kc);
                for (size_t ic = 0; ic < rows; ic += MC) {
                    const size_t mc = std::min(MC, rows - ic);
                    const size_t aoff = g.trans_a ? pc * g.lda + base + ic
                                                 : (base + ic) * g.lda + pc;
                    pack<MR>(pa, g.a + aoff, g.lda, !g.trans_a, mc, kc);
                    tiles(pa, pb, sums + ic * ld, ld, mc, nc, kc, pc == 0);
                }
            }
            finish(g, c, sums, ld, rows, nc);
        }
    }
}

} // namespace avx_bf16::detail
