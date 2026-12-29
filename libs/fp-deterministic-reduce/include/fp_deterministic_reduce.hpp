// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <span>

namespace fp_reduce {

enum class Backend { Auto, Scalar, AVX2 };

struct Options {
    std::size_t workers = 1;  // Includes the calling thread. Zero is treated as one.
    Backend backend = Backend::Auto;
};

// Auto and AVX2 fall back to Scalar when the binary, CPU or OS lacks support.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

// All operations use the same logical element order for every Options setting.
// Empty inputs return positive zero. Use round-to-nearest with gradual underflow.
[[nodiscard]] float neumaier_sum_f32(std::span<const float> x, Options options = {});
[[nodiscard]] double neumaier_sum_f64(std::span<const double> x, Options options = {});

inline constexpr std::size_t block_size = 64;

// Balanced binary64 addition within and across fixed blocks, one final rounding.
[[nodiscard]] float pairwise_tree_sum_f32(std::span<const float> x, Options options = {});

// Exact binary32 products in binary64. Unequal lengths throw std::invalid_argument.
[[nodiscard]] float deterministic_dot_f32(std::span<const float> x, std::span<const float> y,
                                          Options options = {});

// 1 / sqrt(mean(x^2) + epsilon) for a single row. Requires finite epsilon >= 0.
[[nodiscard]] float reproducible_rms_norm_scale(std::span<const float> row,
                                                float epsilon = 1e-5f, Options options = {});

}  // namespace fp_reduce
