// SPDX-License-Identifier: MIT
#pragma once

#include "types.hpp"

#include <concepts>
#include <cstddef>

namespace simd_norm {

template<class T>
concept Element = std::same_as<T, float> || std::same_as<T, fp16> || std::same_as<T, bf16>;

enum class Backend { Auto, Scalar, AVX2 };
enum class Layout { NCL, NLC };
enum class Status { Ok, InvalidArgument, UnsupportedBackend };

struct Options {
    const float* weight = nullptr; // D entries for LayerNorm, C for GroupNorm.
    const float* bias = nullptr;
    float eps = 1e-5f;
    Backend backend = Backend::Auto;
};

template<Element T>
[[nodiscard]] Backend best_backend() noexcept;

// All buffers are dense. Exact x == y is allowed. No partial overlaps.
template<Element T>
[[nodiscard]] Status layernorm(const T* x, T* y, std::size_t rows, std::size_t width,
                               Options options = {}) noexcept;

// Compute residual += x once, then normalize the rounded, stored residual.
// residual and y must be separate buffers.
template<Element T>
[[nodiscard]] Status residual_add_layernorm(const T* x, T* residual, T* y,
                                            std::size_t rows, std::size_t width,
                                            Options options = {}) noexcept;

// Dimensions are always given in N, C, L order, independently of storage layout.
template<Element T>
[[nodiscard]] Status groupnorm(const T* x, T* y, std::size_t n, std::size_t c,
                               std::size_t l, std::size_t groups, Layout layout,
                               bool silu = false, Options options = {}) noexcept;

} // namespace simd_norm
