#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace moe_quant {

inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t blocks_per_chunk = 8;

struct BFloat16 {
    std::uint16_t bits;

    [[nodiscard]] constexpr float to_float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    // Round to nearest even. Preserve NaNs even if all payload bits are low.
    [[nodiscard]] static constexpr BFloat16 from_float(float value) noexcept {
        const auto raw = std::bit_cast<std::uint32_t>(value);
        if ((raw & 0x7fffffffU) > 0x7f800000U) {
            return {static_cast<std::uint16_t>((raw >> 16) | 0x40U)};
        }
        const auto rounded = raw + 0x7fffU + ((raw >> 16) & 1U);
        return {static_cast<std::uint16_t>(rounded >> 16)};
    }
};
static_assert(sizeof(BFloat16) == 2);

struct Block32 {
    std::array<std::int8_t, block_size> q;
    std::array<std::uint8_t, block_size> uint8_offset; // q + 128
    std::int32_t sum_i32; // sum of signed lanes
    float scale_f32;
};
static_assert(sizeof(Block32) == 72);

enum class Backend { automatic, scalar, avx2_fma };

[[nodiscard]] bool avx2_fma_available() noexcept;

// Accept 0..32 elements. Missing lanes and non-finite inputs represent zero.
// Backend::scalar selects the independent reference implementation.
[[nodiscard]] Block32 quantize_block(std::span<const float> input,
                                     Backend backend = Backend::automatic);
[[nodiscard]] Block32 quantize_block(std::span<const BFloat16> input,
                                     Backend backend = Backend::automatic);

} // namespace moe_quant
