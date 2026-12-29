#pragma once

#include "vnni/bf16.hpp"

#include <cstddef>
#include <span>

namespace vnni {

enum class kernel {
    scalar_fp64,
    avx2_1acc,
    unroll2,
    unroll4,
    unroll8,
    unroll8_2row,
    unroll8_4row
};

struct shape {
    std::size_t rows;
    std::size_t k;
    std::size_t tokens;
};

// True when this build and the current CPU/OS support the vector kernels.
// Otherwise all selections use scalar_fp64.
[[nodiscard]] bool has_avx2_fma() noexcept;

// Both inputs must have at least k elements. Null pointers are valid for k = 0.
// Multi-row selections use their single-row remainder kernel for a dot.
[[nodiscard]] double dot_reference(const bf16* weights, const float* x, std::size_t k) noexcept;
[[nodiscard]] double dot_reference(const bf16* weights, const bf16* x, std::size_t k) noexcept;
[[nodiscard]] float dot(const bf16* weights, const float* x, std::size_t k,
                        kernel impl = kernel::unroll8) noexcept;
[[nodiscard]] float dot(const bf16* weights, const bf16* x, std::size_t k,
                        kernel impl = kernel::unroll8) noexcept;

// W[rows][k], X[tokens][k], Y[tokens][rows] are contiguous. Y must be
// disjoint from both inputs. Invalid dimensions or short spans return false
// before any stores. The reference keeps the final result in double.
[[nodiscard]] bool gemv_reference(shape dims, std::span<const bf16> weights,
                                  std::span<const float> x, std::span<double> y) noexcept;
[[nodiscard]] bool gemv_reference(shape dims, std::span<const bf16> weights,
                                  std::span<const bf16> x, std::span<double> y) noexcept;
[[nodiscard]] bool gemv(shape dims, std::span<const bf16> weights, std::span<const float> x,
                        std::span<float> y, kernel impl = kernel::unroll8_4row) noexcept;
[[nodiscard]] bool gemv(shape dims, std::span<const bf16> weights, std::span<const bf16> x,
                        std::span<float> y, kernel impl = kernel::unroll8_4row) noexcept;

} // namespace vnni
