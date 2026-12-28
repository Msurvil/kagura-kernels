// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace iq4xs {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

#pragma pack(push, 1)
struct BlockIQ4XS {
    std::uint16_t d;
    std::uint16_t scales_h;
    std::uint8_t scales_l[4];
    std::uint8_t qs[128];
};
#pragma pack(pop)
static_assert(sizeof(BlockIQ4XS) == 136 && alignof(BlockIQ4XS) == 1);
static_assert(offsetof(BlockIQ4XS, scales_h) == 2 &&
              offsetof(BlockIQ4XS, scales_l) == 4 && offsetof(BlockIQ4XS, qs) == 8);
static_assert(std::is_trivially_copyable_v<BlockIQ4XS>);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[QK_K / 16];
};
static_assert(sizeof(BlockQ8K) == 292 && offsetof(BlockQ8K, bsums) == 260);

// The low and high nibbles of byte j in each group encode j and j+16.
// Pack accepts raw binary16 scale bits, signed scales in [-32,31] and indices in [0,15].
[[nodiscard]] bool pack_iq4xs(std::uint16_t d, std::span<const std::int8_t, 8> scales,
                              std::span<const std::uint8_t, QK_K> indices,
                              BlockIQ4XS& out) noexcept;
[[nodiscard]] bool quantize_iq4xs(std::span<const float, QK_K> x, BlockIQ4XS& out) noexcept;
void dequantize_iq4xs(const BlockIQ4XS& block, std::span<float, QK_K> out) noexcept;

// Caller provides at least x.size()/256 blocks. Input must be finite.
[[nodiscard]] bool quantize_q8_k(std::span<const float> x, std::span<BlockQ8K> out) noexcept;

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] const char* backend_name(Backend backend) noexcept;

// Non-owning, row-major IQ4_XS. The last row does not require trailing padding.
struct MatrixView {
    std::span<const std::byte> bytes;
    std::size_t rows{};
    std::size_t cols{};
    std::size_t stride_bytes{};
    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate; // I x H
    MatrixView up;   // I x H
    MatrixView down; // H x I
    [[nodiscard]] bool valid() const noexcept;
};

// Dense token-major inputs and outputs, 1 <= m <= 8. Buffers must not overlap.
// gemv_fp32 uses unquantized inputs. gemv consumes Q8_K including its group sums.
[[nodiscard]] bool gemv_fp32(MatrixView w, std::span<const float> x,
                             std::span<float> y, std::size_t m = 1) noexcept;
[[nodiscard]] bool gemv(MatrixView w, std::span<const BlockQ8K> x, std::span<float> y,
                        std::size_t m = 1, Backend backend = Backend::Auto) noexcept;

// Includes alignment slack. Zero means invalid shape, batch or size overflow.
[[nodiscard]] std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept;
[[nodiscard]] bool forward(const ExpertView& expert, std::span<const float> x,
                           std::span<float> y, std::size_t m, std::span<std::byte> scratch,
                           Backend backend = Backend::Auto) noexcept;

} // namespace iq4xs
