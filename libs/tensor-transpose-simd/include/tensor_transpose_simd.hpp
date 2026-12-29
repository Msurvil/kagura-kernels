// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

namespace tensor_transpose_simd {

enum class Backend { Auto, Scalar, AVX2 };

// Both Auto and an unavailable AVX2 request fall back to Scalar.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

template <typename T>
concept Element = std::same_as<T, float> || std::same_as<T, std::uint16_t> ||
                  std::same_as<T, std::uint8_t>;

// All layouts use element units and disjoint input/output buffers. Empty
// matrices are no-ops. For nonempty matrices src_ld >= cols, dst_ld >= rows.
void transpose_f32(const float* src, float* dst, std::size_t rows, std::size_t cols,
                   std::size_t src_ld, std::size_t dst_ld, Backend backend = Backend::Auto) noexcept;
void transpose_u16(const std::uint16_t* src, std::uint16_t* dst, std::size_t rows,
                   std::size_t cols, std::size_t src_ld, std::size_t dst_ld,
                   Backend backend = Backend::Auto) noexcept;
void transpose_u8(const std::uint8_t* src, std::uint8_t* dst, std::size_t rows,
                  std::size_t cols, std::size_t src_ld, std::size_t dst_ld,
                  Backend backend = Backend::Auto) noexcept;

// Output axis i corresponds to input axis order[i]. Each stride vector is
// indexed in its own layout. Pointers denote logical index zero, including for
// reversed axes. Invalid ranks or orders return false before touching dst.
template <Element T>
[[nodiscard]] bool permute_nd(const T* src, T* dst, std::span<const std::size_t> shape,
                              std::span<const std::ptrdiff_t> src_strides,
                              std::span<const std::ptrdiff_t> dst_strides,
                              std::span<const std::size_t> order,
                              Backend backend = Backend::Auto) noexcept;

// Convenience overload for two dense row-major layouts.
template <Element T, std::size_t Rank>
[[nodiscard]] bool permute(const T* src, T* dst, const std::array<std::size_t, Rank>& shape,
                           const std::array<std::size_t, Rank>& order,
                           Backend backend = Backend::Auto) noexcept {
    std::array<std::ptrdiff_t, Rank> in{}, out{};
    std::size_t src_step = 1, dst_step = 1;
    for (std::size_t i = Rank; i != 0; --i) {
        const auto axis = i - 1;
        if (order[axis] >= Rank) return false;
        in[axis] = static_cast<std::ptrdiff_t>(src_step);
        out[axis] = static_cast<std::ptrdiff_t>(dst_step);
        src_step *= shape[axis];
        dst_step *= shape[order[axis]];
    }
    return permute_nd(src, dst, shape, in, out, order, backend);
}

// Packed order is [row_panel][k_tile][k_in_tile][row_in_panel]. The
// two inner extents are 8 and 4. Incomplete tiles are zero-filled.
[[nodiscard]] constexpr std::size_t packed_elements(std::size_t rows, std::size_t k) noexcept {
    return (rows / 4 + (rows % 4 != 0)) * (k / 8 + (k % 8 != 0)) * 32;
}

template <Element T>
void pack_k_tile(const T* src, T* packed, std::size_t rows, std::size_t k, std::size_t src_ld,
                 Backend backend = Backend::Auto) noexcept;
template <Element T>
void unpack_k_tile(const T* packed, T* dst, std::size_t rows, std::size_t k, std::size_t dst_ld,
                   Backend backend = Backend::Auto) noexcept;

template <Element T>
void pack_tile_4x8(const T* src, T* packed, std::size_t src_ld = 8,
                   Backend backend = Backend::Auto) noexcept {
    pack_k_tile(src, packed, 4, 8, src_ld, backend);
}

template <Element T>
void unpack_tile_4x8(const T* packed, T* dst, std::size_t dst_ld = 8,
                     Backend backend = Backend::Auto) noexcept {
    unpack_k_tile(packed, dst, 4, 8, dst_ld, backend);
}

} // namespace tensor_transpose_simd
