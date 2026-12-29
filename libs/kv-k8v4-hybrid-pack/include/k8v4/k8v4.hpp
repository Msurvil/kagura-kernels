// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace k8v4 {

inline constexpr std::size_t block_size = 32;

struct BlockK8 {
    std::uint16_t scale;
    std::int8_t qs[block_size];
};

struct BlockV4 {
    std::uint16_t scale;
    std::uint16_t min_val;
    std::uint8_t qs[block_size / 2];  // Even dimension in the low nibble.
};

static_assert(sizeof(BlockK8) == 34 && offsetof(BlockK8, qs) == 2);
static_assert(sizeof(BlockV4) == 20 && offsetof(BlockV4, min_val) == 2 &&
              offsetof(BlockV4, qs) == 4);

enum class Backend { Auto, Scalar, AVX2 };

// AVX2 requires FMA and OS support for YMM state. Unavailable requests fall back to Scalar.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

// Spans must not overlap. Supply exactly 32 floats per block. A shape error
// leaves the destination unchanged and returns false (quiet NaN for dot).
bool pack_k8(std::span<const float> src, std::span<BlockK8> dst,
             Backend backend = Backend::Auto) noexcept;
bool unpack_k8(std::span<const BlockK8> src, std::span<float> dst,
               Backend backend = Backend::Auto) noexcept;
bool pack_v4(std::span<const float> src, std::span<BlockV4> dst,
             Backend backend = Backend::Auto) noexcept;
bool unpack_v4(std::span<const BlockV4> src, std::span<float> dst,
               Backend backend = Backend::Auto) noexcept;

[[nodiscard]] float dot_q_k8(std::span<const float> query, std::span<const BlockK8> key,
                             Backend backend = Backend::Auto) noexcept;
bool accum_v4(std::span<const BlockV4> value, float weight, std::span<float> out,
              Backend backend = Backend::Auto) noexcept;

// Token-major caches with query.size()/32 blocks per token. Overwrites out
// with softmax(Q K^T / sqrt(D)) V. D must be positive. Empty caches yield zeros.
bool attention_decode_k8v4(std::span<const float> query, std::span<const BlockK8> keys,
                           std::span<const BlockV4> values, std::span<float> out,
                           Backend backend = Backend::Auto) noexcept;

}  // namespace k8v4
