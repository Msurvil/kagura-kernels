// SPDX-License-Identifier: MIT
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

namespace simd_rmsnorm_rope {

struct fp16 {
    std::uint16_t bits{};
    fp16() = default;
    explicit fp16(float value) noexcept;
    explicit operator float() const noexcept;
};

struct bf16 {
    std::uint16_t bits{};
    bf16() = default;
    explicit bf16(float value) noexcept;
    explicit operator float() const noexcept;
};

static_assert(sizeof(fp16) == 2 && sizeof(bf16) == 2);

template<class T>
concept Element = std::same_as<T, float> || std::same_as<T, fp16> || std::same_as<T, bf16>;

enum class Backend { Auto, Scalar, AVX2 };
enum class Status { Ok, InvalidArgument, UnsupportedBackend };
enum class Layout { GPTJ, NeoX };
enum class Scaling { Standard, NTK, YaRN };

struct RopeConfig {
    Scaling scaling = Scaling::Standard;
    double theta_base = 10000.0;
    double scale_factor = 1.0;
    std::size_t original_context_length = 4096;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    float mscale = 1.0f;
};

struct Shape {
    std::size_t n_tokens;
    std::size_t n_heads;
    std::size_t head_dim;
};

// Both tables are contiguous [n_positions, rotary_dim / 2].
struct RopeTables {
    const float* cos;
    const float* sin;
    std::size_t n_positions;
    std::size_t rotary_dim;
};

// Auto selects the fastest supported implementation for the element type.
template<Element T>
[[nodiscard]] Backend best_backend() noexcept;

// x and y are [rows, hidden_dim]. weight is [hidden_dim]. y may equal x.
template<Element T>
[[nodiscard]] Status rmsnorm(const T* x, const T* weight, T* y, std::size_t rows,
                             std::size_t hidden_dim, float eps = 1e-6f,
                             Backend backend = Backend::Auto) noexcept;

// First store residual += x in the tensor format, then normalize that value.
// residual is [rows, hidden_dim] and must be distinct from x and y.
template<Element T>
[[nodiscard]] Status rmsnorm_residual(const T* x, T* residual, const T* weight, T* y,
                                      std::size_t rows, std::size_t hidden_dim,
                                      float eps = 1e-6f, Backend backend = Backend::Auto) noexcept;

[[nodiscard]] Status rope_precompute_tables(float* cos, float* sin, std::size_t n_positions,
                                            std::size_t rotary_dim, RopeConfig config = {}) noexcept;

// x and y are contiguous [tokens, heads, head_dim]. y may equal x.
// positions contains one nonnegative index per token, shared by all heads.
template<Element T>
[[nodiscard]] Status rope_apply(const T* x, T* y, Shape shape, const std::int32_t* positions,
                                RopeTables tables, Layout layout,
                                Backend backend = Backend::Auto) noexcept;

// Normalize the whole head with shared weight[head_dim], then rotate the prefix.
// The normalized intermediate remains in FP32, even for 16-bit tensor formats.
template<Element T>
[[nodiscard]] Status rmsnorm_rope_fused(const T* x, const T* weight, T* y, Shape shape,
                                        const std::int32_t* positions, RopeTables tables,
                                        Layout layout, float eps = 1e-6f,
                                        Backend backend = Backend::Auto) noexcept;

} // namespace simd_rmsnorm_rope
