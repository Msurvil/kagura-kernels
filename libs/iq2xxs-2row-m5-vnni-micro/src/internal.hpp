#pragma once

#include <iq2xxs/iq2xxs.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace iq2xxs::detail {
using std::size_t;

static_assert(std::endian::native == std::endian::little);
static_assert(std::numeric_limits<float>::is_iec559);

inline float fp16(std::uint16_t bits) noexcept {
    const unsigned e = (bits >> 10) & 31u;
    const unsigned m = bits & 1023u;
    const unsigned sign = (bits & 0x8000u) << 16;
    if (e == 0) {
        const float fraction = static_cast<float>(m) * 0x1p-24f;
        return sign ? -fraction : fraction;
    }
    return std::bit_cast<float>(sign | ((e == 31 ? 255 : e + 112) << 23) | (m << 13));
}

inline std::uint32_t word(const std::uint16_t* p) noexcept {
    std::uint32_t value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

inline float q8_scale(float peak) noexcept {
    return peak == 0 ? 0 : std::max(peak / 127.0f, std::numeric_limits<float>::min());
}

inline float swiglu(float gate, float up) noexcept {
    return (gate / (1.0f + std::exp(-gate))) * up;
}

struct Matrix {
    const BlockIQ2XXS* w;
    const BlockIQ2XXS* up; // null for plain matmul
    const BlockQ8K* qx;
    size_t tokens, rows, blocks;
    float* out;
    size_t stride;
    Tile tile;
};

struct Kernels {
    void (*quantize)(const float*, BlockQ8K*, size_t count) noexcept;
    void (*multiply)(const Matrix&) noexcept;
};

extern const Kernels scalar;
#if IQ2XXS_X86
extern const Kernels avx2;
extern const Kernels vnni;
void quantize_avx2(const float*, BlockQ8K*, size_t) noexcept;
#endif
} // namespace iq2xxs::detail
