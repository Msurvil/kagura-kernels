// SPDX-License-Identifier: MIT
#pragma once

#include "tensor_transpose_simd.hpp"

#include <algorithm>
#include <cstring>

namespace tensor_transpose_simd::detail {

using std::size_t;

template <Element T>
struct Kernels {
    void (*transpose)(const T*, T*, size_t, size_t, size_t, size_t) noexcept;
    void (*pack)(const T*, T*, size_t, size_t, size_t) noexcept;
    void (*unpack)(const T*, T*, size_t, size_t, size_t) noexcept;
};

#ifdef TTS_HAVE_AVX2
extern const Kernels<float> avx2_f32;
extern const Kernels<std::uint16_t> avx2_u16;
extern const Kernels<std::uint8_t> avx2_u8;
#endif

// Copy representations, including signaling NaNs and signed zeros.
template <Element T>
inline void transpose_rectangle(const T* src, T* dst, size_t rows, size_t cols,
                                size_t src_ld, size_t dst_ld) noexcept {
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            std::memcpy(dst + c * dst_ld + r, src + r * src_ld + c, sizeof(T));
}

// Full microtiles stay inside a cache block. Only the final blocks can
// have short rows or columns. The two edge rectangles never overlap.
template <size_t Edge, Element T, class Microtile>
void blocked(const T* src, T* dst, size_t rows, size_t cols, size_t src_ld, size_t dst_ld,
             Microtile tile) noexcept {
    // The two active 64x64 blocks hold at most 32 KiB of element data.
    constexpr size_t block = 64;
    static_assert(block % Edge == 0);
    if (rows == 0 || cols == 0) return;
    for (size_t j = 0; j < cols; j += block) {
        const size_t width = std::min(block, cols - j);
        for (size_t i = 0; i < rows; i += block) {
            const size_t height = std::min(block, rows - i);
            const T* in = src + i * src_ld + j;
            T* out = dst + j * dst_ld + i;
            const size_t h = height - height % Edge;
            const size_t w = width - width % Edge;
            for (size_t c = 0; c < w; c += Edge)
                for (size_t r = 0; r < h; r += Edge)
                    tile(in + r * src_ld + c, out + c * dst_ld + r, src_ld, dst_ld);
            if (width != w)
                transpose_rectangle(in + w, out + w * dst_ld, height, width - w, src_ld, dst_ld);
            if (height != h)
                transpose_rectangle(in + h * src_ld, out + h, height - h, w, src_ld, dst_ld);
        }
    }
}

template <bool Pack, Element T>
inline void panel_edge(const T* src, T* dst, size_t rows, size_t k, size_t ld) noexcept {
    if constexpr (Pack) {
        std::memset(dst, 0, 32 * sizeof(T));
        transpose_rectangle(src, dst, rows, k, ld, 4);
    } else {
        transpose_rectangle(src, dst, k, rows, 4, ld);
    }
}

template <bool Pack, Element T, class Microtile>
void panels(const T* src, T* dst, size_t rows, size_t k, size_t ld, Microtile tile) noexcept {
    if (rows == 0 || k == 0) return;
    size_t offset = 0;
    for (size_t r = 0; r < rows; r += 4) {
        for (size_t c = 0; c < k; c += 8, offset += 32) {
            const size_t matrix = r * ld + c;
            const T* in = src + (Pack ? matrix : offset);
            T* out = dst + (Pack ? offset : matrix);
            if (rows - r >= 4 && k - c >= 8) {
                tile(in, out, ld);
            } else {
                panel_edge<Pack>(in, out, std::min<size_t>(4, rows - r),
                                 std::min<size_t>(8, k - c), ld);
            }
        }
    }
}

} // namespace tensor_transpose_simd::detail
