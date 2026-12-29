// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <span>

namespace mla {

enum class Backend { Auto, Scalar, AVX2 };
enum class CacheType { FP32, FP16, BF16 };
enum class Status { Success, InvalidArgument, InsufficientScratch, UnsupportedBackend };

struct Shape {
    std::size_t n_heads;
    std::size_t d_c;
    std::size_t d_rope;
    std::size_t d_nope;
    std::size_t d_v;
    std::size_t seq_len;
};

// Dense row-major tensors. The two RoPE inputs are already rotated.
// Use std::as_bytes on native float or uint16_t spans for the cache.
struct Inputs {
    std::span<const float> q_nope;       // [n_heads, d_nope]
    std::span<const float> q_pe;         // [n_heads, d_rope]
    std::span<const float> w_uk;         // [n_heads, d_nope, d_c]
    std::span<const float> w_uv;         // [n_heads, d_v, d_c]
    std::span<const std::byte> c_kv;     // [seq_len, d_c]
    std::span<const std::byte> k_pe;     // [seq_len, d_rope]
    CacheType cache_type = CacheType::FP32;
    float scale = 0.0f;                  // zero selects 1/sqrt(d_nope + d_rope)
};

// True only when compiled in and supported by both CPU and OS.
[[nodiscard]] bool avx2_available() noexcept;

// Sufficient for either path, any backend and any starting byte alignment.
// Returns zero for empty shapes or sizes that would overflow.
[[nodiscard]] std::size_t mla_scratch_bytes(const Shape& shape) noexcept;

// Output is [n_heads, d_v]. Output and scratch must be disjoint from
// each other and all inputs. Errors leave output untouched.
[[nodiscard]] Status mla_decode(const Shape& shape, const Inputs& inputs,
                                std::span<float> output, std::span<std::byte> scratch,
                                Backend backend = Backend::Auto) noexcept;

// Reference path. Materializes one head's key and value per cached token.
[[nodiscard]] Status mla_decode_explicit(const Shape& shape, const Inputs& inputs,
                                         std::span<float> output, std::span<std::byte> scratch,
                                         Backend backend = Backend::Auto) noexcept;

} // namespace mla
