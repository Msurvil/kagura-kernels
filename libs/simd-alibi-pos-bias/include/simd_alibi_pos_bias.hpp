// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace pos_bias {

enum class Backend { Auto, Scalar, AVX2 };

// Both Auto and AVX2 fall back to Scalar when AVX2 + FMA is unavailable.
[[nodiscard]] bool avx2_available() noexcept;

// Write n_heads slopes in Press et al. order, including the interleaved extras.
void alibi_slopes(std::size_t n_heads, float* out_slopes) noexcept;

// Scores are contiguous [n_heads][kv_len]. Key indices start at zero.
// A positive window keeps distances < window_size. Zero disables the window.
// Positive softcap applies cap*tanh((score + bias)/cap) to visible keys only.
void apply_alibi_causal_f32(float* scores, std::size_t n_heads, std::size_t q_pos,
                            std::size_t kv_len, const float* slopes,
                            std::size_t window_size = 0, float softcap = 0.0f,
                            Backend backend = Backend::Auto) noexcept;

// rel_pos = key - query. Positive positions use the upper half in bidirectional
// mode and map to bucket zero in causal mode. Invalid configurations return -1.
[[nodiscard]] std::int32_t t5_relative_position_bucket(
    std::int32_t rel_pos, bool bidirectional, std::int32_t num_buckets = 32,
    std::int32_t max_distance = 128) noexcept;

// Read and write eight contiguous int32 lanes. No alignment requirement.
void t5_relative_position_bucket8(const std::int32_t* rel_pos, std::int32_t* out,
                                  bool bidirectional, std::int32_t num_buckets = 32,
                                  std::int32_t max_distance = 128,
                                  Backend backend = Backend::Auto) noexcept;

// Weights are contiguous [n_heads][num_buckets]. Causal mode masks future
// keys. Bidirectional windows restrict absolute distance in both directions.
// Require at least two buckets per direction and max_distance > exact range
// (half the buckets per direction, rounded down). Invalid settings do nothing.
void apply_t5_bias_f32(float* scores, std::size_t n_heads, std::size_t q_pos,
                       std::size_t kv_len, const float* weights,
                       bool bidirectional = false, std::int32_t num_buckets = 32,
                       std::int32_t max_distance = 128, std::size_t window_size = 0,
                       float softcap = 0.0f, Backend backend = Backend::Auto) noexcept;

} // namespace pos_bias
