#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>

namespace mxfp4 {

using Codes = std::array<std::uint8_t, 32>;
using Packed = std::array<std::uint8_t, 16>;

struct Block {
    std::uint8_t scale;
    Packed packed;
};
static_assert(sizeof(Block) == 17 && alignof(Block) == 1);

enum class Backend { automatic, scalar, avx2 };
bool avx2_available() noexcept;

class Codec {
public:
    explicit Codec(Backend backend = Backend::automatic);
    Backend backend() const noexcept { return backend_; }
    Block pack(std::span<const std::uint8_t, 32> codes, std::uint8_t scale) const;
    Codes unpack(const Block& block) const noexcept;

private:
    Backend backend_;
    bool (*pack_)(const std::uint8_t*, std::uint8_t*) noexcept;
    void (*unpack_)(const std::uint8_t*, std::uint8_t*) noexcept;
};

// Convert the low nibble directly to binary32 bits, independently of the
// floating-point environment (including subnormal handling).
constexpr std::uint32_t dequantize_bits(std::uint8_t code, std::uint8_t scale) noexcept {
    if (scale == 255) return 0x7fc00000u;
    const std::uint32_t sign = std::uint32_t(code & 8u) << 28;
    constexpr std::uint32_t half_units[] = {0, 1, 2, 3, 4, 6, 8, 12};
    const auto units = half_units[code & 7u];
    if (units == 0) return sign;

    // Value = units * 2^(scale - 128). Normalize at the leading one.
    const int leading = static_cast<int>(std::bit_width(units)) - 1;
    const int exponent = scale - 1 + leading;
    if (exponent >= 255) return sign | 0x7f800000u;
    if (exponent <= 0) return sign | (units << (scale + 21));
    return sign | (std::uint32_t(exponent) << 23) | ((units << (23 - leading)) & 0x7fffffu);
}

constexpr float dequantize(std::uint8_t code, std::uint8_t scale) noexcept {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    return std::bit_cast<float>(dequantize_bits(code, scale));
}

} // namespace mxfp4
