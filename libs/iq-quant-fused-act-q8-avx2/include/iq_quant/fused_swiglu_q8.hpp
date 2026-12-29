// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace iq_quant {

inline constexpr std::size_t kBlockSize = 256;
inline constexpr std::size_t kGroupSize = 16;
inline constexpr std::size_t kIntermediateSize = 2304;
inline constexpr std::size_t kBlocksPerRow = kIntermediateSize / kBlockSize;

struct BlockQ8K {
    float d;
    std::int8_t qs[kBlockSize];
    std::int16_t bsums[kBlockSize / kGroupSize];
};

static_assert(sizeof(BlockQ8K) == 292 && offsetof(BlockQ8K, qs) == 4 &&
              offsetof(BlockQ8K, bsums) == 260);
static_assert(std::is_trivially_copyable_v<BlockQ8K> && std::is_standard_layout_v<BlockQ8K>);

enum class Backend { Auto, Scalar, AVX2_FMA };

// Auto selects this backend. An unsupported AVX2_FMA request falls back to Scalar.
[[nodiscard]] Backend best_backend() noexcept;

// Counts are in blocks for all functions. Each input has 256 * blocks finite floats.
// Keep output separate from inputs unless using fused_swiglu_q8_inplace.
// Zero blocks is a no-op. No SIMD alignment or caller-provided scratch is needed.
void fused_swiglu_q8(const float* gate, const float* up, BlockQ8K* out,
                     std::size_t blocks, Backend backend = Backend::Auto) noexcept;

// Overwrite the start of gate with blocks * sizeof(BlockQ8K) packed bytes.
// The up buffer must be disjoint from gate.
// Read a packed block using memcpy into a BlockQ8K object.
void fused_swiglu_q8_inplace(float* gate, const float* up, std::size_t blocks,
                             Backend backend = Backend::Auto) noexcept;

// Two-pass baseline. activations holds 256 * blocks floats.
void swiglu_f32(const float* gate, const float* up, float* activations,
                std::size_t blocks, Backend backend = Backend::Auto) noexcept;
void quantize_q8k(const float* activations, BlockQ8K* out, std::size_t blocks,
                  Backend backend = Backend::Auto) noexcept;

} // namespace iq_quant
