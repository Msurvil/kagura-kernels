// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace q6k {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_m = 8;

struct BlockQ6K {
    std::uint8_t ql[128];
    std::uint8_t qh[64];
    std::int8_t scales[16];
    std::uint16_t d;  // IEEE binary16 bits
};
static_assert(sizeof(BlockQ6K) == 210);
static_assert(offsetof(BlockQ6K, qh) == 128 && offsetof(BlockQ6K, scales) == 192 &&
              offsetof(BlockQ6K, d) == 208);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16];  // sums of consecutive groups of 16 codes
};
static_assert(sizeof(BlockQ8K) == 292);

// Pack one block of signed codes in [-32, 31] in logical weight order.
[[nodiscard]] bool pack_q6k(std::span<const std::int8_t> codes,
                            std::span<const std::int8_t> scales,
                            std::uint16_t d, BlockQ6K& out) noexcept;

// Quantizers accept whole, nonempty blocks of finite inputs. Output spans
// may have extra capacity. Input and output storage must be disjoint.
[[nodiscard]] bool quantize_q6k(std::span<const float> input,
                                std::span<BlockQ6K> out) noexcept;
[[nodiscard]] bool dequantize_q6k(std::span<const BlockQ6K> input,
                                  std::span<float> out) noexcept;
[[nodiscard]] bool quantize_q8k(std::span<const float> input,
                                std::span<BlockQ8K> out) noexcept;

struct LmHeadView {
    // Native-endian Q6_K rows. Padding between rows is allowed.
    std::span<const std::byte> weights;
    std::size_t vocab_size{};
    std::size_t hidden_dim{};
    std::size_t row_stride_bytes{};

    [[nodiscard]] bool valid() const noexcept;
};

struct TopKEntry {
    std::uint32_t token_id;
    float logit;
};

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };
[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool backend_available(Backend backend) noexcept;

// x is [m, hidden_dim], logits is [m, vocab_size]. Both are row-major.
// Supply m * hidden_dim / QK_K scratch blocks.
// All buffers must be disjoint. Returns false on invalid shapes, insufficient
// capacity, nonfinite x, or an unavailable explicit backend.
[[nodiscard]] bool lmhead_gemv_q6k(
    LmHeadView view, std::size_t m, std::span<const float> x,
    std::span<BlockQ8K> scratch, std::span<float> logits,
    Backend backend = Backend::Auto) noexcept;

// Output is [m, k], sorted by descending logit then ascending token ID.
// The scan splits large chunk sizes internally to bound stack usage.
[[nodiscard]] bool lmhead_topk_q6k(
    LmHeadView view, std::size_t m, std::span<const float> x,
    std::span<BlockQ8K> scratch, std::span<TopKEntry> out, std::size_t k,
    std::size_t chunk_size = 64, Backend backend = Backend::Auto) noexcept;

}  // namespace q6k
