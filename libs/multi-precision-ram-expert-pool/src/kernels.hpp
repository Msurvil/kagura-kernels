// SPDX-License-Identifier: MIT
#pragma once
#include <mpram/pool.hpp>
#include <array>
#include <bit>
#include <limits>

namespace mpram::detail {

using Byte = unsigned char;
struct Q8 {
    std::int8_t values[32];
    float scale;
};
using Quantize = void (*)(const float*, Q8*) noexcept;
using Dot = float (*)(const Byte*, const Q8*, std::size_t columns) noexcept;
struct Kernels {
    Backend backend;
    Quantize quantize; // One group of 32
    Dot dot[3];        // Indexed by Format
};

extern const Kernels scalar;
#if defined(MPRAM_X86)
extern const Kernels avx2, avx_vnni;
void quantize_avx2(const float*, Q8*) noexcept;
#endif
const Kernels& resolve(Backend);
void warm_pause(bool waitpkg) noexcept;
bool pin_thread(Core) noexcept;

inline unsigned load16(const Byte* p) noexcept {
    return p[0] | (unsigned(p[1]) << 8);
}
inline std::uint32_t load32(const Byte* p) noexcept {
    return load16(p) | (std::uint32_t(load16(p + 2)) << 16);
}

// Convert a binary16 scale without requiring F16C.
constexpr float half(unsigned h) noexcept {
    const auto bits = (h & 0x7fffu) << 13;
    const auto sign = (h & 0x8000u) << 16;
    if (bits < 0x00800000u)
        return static_cast<float>(h & 1023) * (sign ? -0x1p-24f : 0x1p-24f);
    const auto bias = bits >= 0x0f800000u ? 0x70000000u : 0x38000000u;
    return std::bit_cast<float>(sign | (bits + bias));
}

// E2M1 lookup values are doubled, so fold 0.5 into the exponent.
inline constexpr auto mx_scale = [] {
    std::array<float, 256> table{};
    table[0] = 0x1p-128f;
    table[1] = 0x1p-127f;
    for (unsigned e = 2; e < 256; ++e)
        table[e] = std::bit_cast<float>((e - 1u) << 23);
    return table;
}();
alignas(16) inline constexpr std::int8_t e2m1[16] =
    {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

} // namespace mpram::detail
