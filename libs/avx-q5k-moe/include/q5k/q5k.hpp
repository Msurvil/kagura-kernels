// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace q5k {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_tokens = 8;

struct BlockQ5K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
};
static_assert(std::is_trivially_copyable_v<BlockQ5K> && sizeof(BlockQ5K) == 176);
static_assert(offsetof(BlockQ5K, scales) == 4 && offsetof(BlockQ5K, qh) == 16 &&
              offsetof(BlockQ5K, qs) == 48);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16];  // Signed sum of each consecutive group of 16.
};
static_assert(sizeof(BlockQ8K) == 292);

std::uint16_t float_to_fp16(float x) noexcept;
float fp16_to_float(std::uint16_t bits) noexcept;

// Raw codes in logical order. Each group of 32 uses one scale and one minimum.
struct Q5KCodes {
    std::uint16_t d, dmin;
    std::uint8_t scales[8], mins[8], values[QK_K];
};
[[nodiscard]] bool pack_q5k(const Q5KCodes& codes, BlockQ5K& dst) noexcept;

// Quantizers consume complete blocks of finite inputs. Destinations may be larger.
[[nodiscard]] bool quantize_q5k(std::span<const float> src, std::span<BlockQ5K> dst) noexcept;
[[nodiscard]] bool dequantize_q5k(std::span<const BlockQ5K> src, std::span<float> dst) noexcept;
[[nodiscard]] bool quantize_q8k(std::span<const float> src, std::span<BlockQ8K> dst) noexcept;

// Rows are sequences of little-endian blocks. No alignment requirement on storage.
struct MatrixView {
    std::span<const std::byte> data{};
    std::size_t rows{}, cols{}, row_stride_bytes{};
    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate, up, down;  // [I,H], [I,H], [H,I]
    [[nodiscard]] bool valid() const noexcept;
};

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

// Reference uses one FP32 input vector. gemv uses M contiguous rows of Q8_K
// activations and produces M contiguous FP32 vectors, each of length weights.rows.
[[nodiscard]] bool gemv_reference(const MatrixView& weights, std::span<const float> input,
                                  std::span<float> output) noexcept;
[[nodiscard]] bool gemv(const MatrixView& weights, std::size_t m,
                        std::span<const BlockQ8K> input, std::span<float> output,
                        Backend backend = Backend::Auto) noexcept;

// Returns zero for invalid shapes or M. Scratch may start at any byte address.
[[nodiscard]] std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept;
// Input and output are [M,H] and may coincide. Keep scratch separate from all
// other storage and keep weights read-only for the duration of the call.
[[nodiscard]] bool forward(const ExpertView& expert, std::size_t m,
                           std::span<const float> input, std::span<float> output,
                           std::span<std::byte> scratch,
                           Backend backend = Backend::Auto) noexcept;

}  // namespace q5k
