#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace vision_patch_norm {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Stored as native-endian BF16 bits. Round once from the FP32 result.
using BFloat16 = std::uint16_t;

[[nodiscard]] constexpr BFloat16 to_bfloat16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        // Quiet NaNs and retain the sign and the high payload bits.
        return static_cast<BFloat16>((bits >> 16) | 0x40U);
    }
    const std::uint32_t bias = 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<BFloat16>((bits + bias) >> 16);
}

[[nodiscard]] constexpr float to_float(BFloat16 bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

} // namespace vision_patch_norm
