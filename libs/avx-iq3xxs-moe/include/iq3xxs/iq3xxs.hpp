// SPDX-License-Identifier: MIT
#pragma once

#include "tables.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace iq3xxs {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_batch = 8;

struct BlockIQ3XXS {
    std::uint16_t d;
    std::uint8_t qs[96];
};
static_assert(sizeof(BlockIQ3XXS) == 98 && offsetof(BlockIQ3XXS, qs) == 2);
static_assert(std::is_trivially_copyable_v<BlockIQ3XXS>);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16];
};
static_assert(sizeof(BlockQ8K) == 292 && offsetof(BlockQ8K, bsums) == 260);

float fp16_to_fp32(std::uint16_t bits) noexcept;
std::uint16_t fp32_to_fp16(float x) noexcept;

// Offline fitter. Rejects nonfinite data and scales outside the finite FP16 range.
bool quantize_iq3xxs(std::span<const float, QK_K> input, BlockIQ3XXS& block) noexcept;
void dequantize_iq3xxs(const BlockIQ3XXS& block, std::span<float, QK_K> output) noexcept;

// One output block per 256 contiguous input floats. The caller owns both spans.
bool quantize_q8_k(std::span<const float> input, std::span<BlockQ8K> output) noexcept;

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
bool available(Backend backend) noexcept;
Backend best_backend() noexcept;

// Row-major packed matrices. All strides are in bytes, zero selects tight rows.
// The caller guarantees the backing memory extends through the last packed row.
struct MatrixView {
    const void* data = nullptr;
    std::size_t rows = 0, cols = 0;
    std::size_t stride = 0;

    bool valid() const noexcept;
};

struct ExpertView {
    const void *gate = nullptr, *up = nullptr, *down = nullptr;
    std::size_t hidden_dim = 0, inter_dim = 0;
    std::size_t gate_stride = 0, up_stride = 0, down_stride = 0;

    bool valid() const noexcept;
    MatrixView gate_matrix() const noexcept { return {gate, inter_dim, hidden_dim, gate_stride}; }
    MatrixView up_matrix() const noexcept { return {up, inter_dim, hidden_dim, up_stride}; }
    MatrixView down_matrix() const noexcept { return {down, hidden_dim, inter_dim, down_stride}; }
};

// Token-major dense buffers, M in [1, 8]. Inputs, outputs and scratch must be disjoint.
bool gemv_reference(MatrixView weights, std::size_t m, std::span<const float> x,
                    std::span<float> y) noexcept;
bool gemv(MatrixView weights, std::size_t m, std::span<const BlockQ8K> x,
          std::span<float> y, Backend backend = Backend::Auto) noexcept;

// Includes alignment padding. Returns zero for invalid shapes or overflow.
std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept;
bool forward(const ExpertView& expert, std::size_t m, std::span<const float> x,
             std::span<float> y, std::span<std::byte> scratch,
             Backend backend = Backend::Auto) noexcept;

} // namespace iq3xxs
