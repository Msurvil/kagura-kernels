#include "kernels.hpp"

#include <algorithm>
#include <immintrin.h>
#include <memory>

namespace muon::detail {
namespace {

constexpr std::size_t mr = 6;
constexpr std::size_t nr = 16;
constexpr std::size_t block_rows = 96;
static_assert(panel_cols % nr == 0 && block_rows % mr == 0);

// Transpose eight rows into one half of a packed strip. Interleave pairs,
// collect four rows within each lane, then join the low and high row groups.
inline void pack_eight(const float* src, std::size_t stride, float* dst) noexcept {
    __m256 groups[8];
    for (std::size_t r = 0; r < 8; r += 4) {
        const __m256 a = _mm256_loadu_ps(src + r * stride);
        const __m256 b = _mm256_loadu_ps(src + (r + 1) * stride);
        const __m256 c = _mm256_loadu_ps(src + (r + 2) * stride);
        const __m256 d = _mm256_loadu_ps(src + (r + 3) * stride);
        const __m256 ab0 = _mm256_unpacklo_ps(a, b);
        const __m256 ab1 = _mm256_unpackhi_ps(a, b);
        const __m256 cd0 = _mm256_unpacklo_ps(c, d);
        const __m256 cd1 = _mm256_unpackhi_ps(c, d);
        groups[r]     = _mm256_shuffle_ps(ab0, cd0, 0x44);
        groups[r + 1] = _mm256_shuffle_ps(ab0, cd0, 0xee);
        groups[r + 2] = _mm256_shuffle_ps(ab1, cd1, 0x44);
        groups[r + 3] = _mm256_shuffle_ps(ab1, cd1, 0xee);
    }
    for (std::size_t i = 0; i < 4; ++i) {
        _mm256_store_ps(dst + i * nr, _mm256_permute2f128_ps(groups[i], groups[i + 4], 0x20));
        _mm256_store_ps(dst + (i + 4) * nr,
                        _mm256_permute2f128_ps(groups[i], groups[i + 4], 0x31));
    }
}

// Each depth step reads two adjacent vectors. For a Gram product, transpose
// just this strip of the right operand into the panel, never the whole matrix.
template<bool Gram>
void pack(const Product& p, float* dst, std::size_t j, std::size_t k,
          std::size_t width, std::size_t depth) noexcept {
    if (width < nr) {
        std::fill_n(dst, depth * nr, 0.0f);
    }
    if constexpr (Gram) {
        std::size_t first_scalar = 0;
        if (width == nr) {
            for (; first_scalar + 8 <= depth; first_scalar += 8) {
                const float* src = p.right + j * p.inner + k + first_scalar;
                float* target = dst + first_scalar * nr;
                pack_eight(src, p.inner, target);
                pack_eight(src + 8 * p.inner, p.inner, target + 8);
            }
        }
        for (std::size_t c = 0; c < width; ++c) {
            const float* src = p.right + (j + c) * p.inner + k;
            for (std::size_t d = first_scalar; d < depth; ++d) {
                dst[d * nr + c] = src[d];
            }
        }
    } else {
        for (std::size_t d = 0; d < depth; ++d) {
            std::copy_n(p.right + (k + d) * p.cols + j, width, dst + d * nr);
        }
    }
}

// Six rows keep twelve independent vector sums live across the depth loop.
template<std::size_t Rows>
inline void tile(const float* a, std::size_t lda, const float* b, std::size_t depth,
                 float* out, std::size_t ldc, bool accumulate) noexcept {
    __m256 lo[Rows], hi[Rows];
    for (std::size_t r = 0; r < Rows; ++r) {
        lo[r] = accumulate ? _mm256_loadu_ps(out + r * ldc) : _mm256_setzero_ps();
        hi[r] = accumulate ? _mm256_loadu_ps(out + r * ldc + 8) : _mm256_setzero_ps();
    }
    for (std::size_t d = 0; d < depth; ++d) {
        const __m256 b0 = _mm256_load_ps(b + d * nr);
        const __m256 b1 = _mm256_load_ps(b + d * nr + 8);
        for (std::size_t r = 0; r < Rows; ++r) {
            const __m256 x = _mm256_broadcast_ss(a + r * lda + d);
            lo[r] = _mm256_fmadd_ps(x, b0, lo[r]);
            hi[r] = _mm256_fmadd_ps(x, b1, hi[r]);
        }
    }
    for (std::size_t r = 0; r < Rows; ++r) {
        _mm256_storeu_ps(out + r * ldc, lo[r]);
        _mm256_storeu_ps(out + r * ldc + 8, hi[r]);
    }
}

template<std::size_t Rows>
void run_tile(const Product& p, const float* strip, std::size_t i, std::size_t j,
              std::size_t k, std::size_t depth) noexcept {
    const float* a = p.left + i * p.inner + k;
    float* out = p.output + i * p.cols + j;
    const std::size_t width = p.cols - j;
    if (width >= nr) {
        tile<Rows>(a, p.inner, strip, depth, out, p.cols, k != 0);
        return;
    }

    // Avoid even a speculative vector load past a short last row.
    alignas(32) float edge[Rows * nr]{};
    if (k != 0) {
        for (std::size_t r = 0; r < Rows; ++r) {
            std::copy_n(out + r * p.cols, width, edge + r * nr);
        }
    }
    tile<Rows>(a, p.inner, strip, depth, edge, nr, k != 0);
    for (std::size_t r = 0; r < Rows; ++r) {
        std::copy_n(edge + r * nr, width, out + r * p.cols);
    }
}

template<bool Gram>
void blocked(float* panel, const Product& p) noexcept {
    for (std::size_t jc = 0; jc < p.cols; jc += panel_cols) {
        const auto jend = std::min(jc + panel_cols, p.cols);
        for (std::size_t k = 0; k < p.inner; k += panel_depth) {
            const auto depth = std::min(panel_depth, p.inner - k);
            for (std::size_t j = jc; j < jend; j += nr) {
                pack<Gram>(p, panel + (j - jc) * depth, j, k,
                           std::min(nr, jend - j), depth);
            }
            for (std::size_t ib = Gram ? jc : 0; ib < p.rows; ib += block_rows) {
                const auto iend = std::min(ib + block_rows, p.rows);
                for (std::size_t j = jc; j < jend; j += nr) {
                    const float* strip = panel + (j - jc) * depth;
                    // Keep the tiles crossing the diagonal, skip those above it.
                    std::size_t i = Gram ? std::max(ib, j - j % mr) : ib;
                    for (; i + mr <= iend; i += mr) {
                        run_tile<mr>(p, strip, i, j, k, depth);
                    }
                    for (; i < iend; ++i) {
                        run_tile<1>(p, strip, i, j, k, depth);
                    }
                }
            }
        }
    }
    if constexpr (Gram) {
        for (std::size_t i = 0; i < p.rows; ++i) {
            for (std::size_t j = i + 1; j < p.cols; ++j) {
                p.output[i * p.cols + j] = p.output[j * p.cols + i];
            }
        }
    }
}

} // namespace

void multiply_avx2(float* panel, const Product& product) noexcept {
    void* buffer = panel;
    std::size_t bytes = panel_size * sizeof(float);
    panel = static_cast<float*>(std::align(panel_alignment, panel_cols * panel_depth * sizeof(float),
                                          buffer, bytes));
    if (product.gram) {
        blocked<true>(panel, product);
    } else {
        blocked<false>(panel, product);
    }
}

} // namespace muon::detail
