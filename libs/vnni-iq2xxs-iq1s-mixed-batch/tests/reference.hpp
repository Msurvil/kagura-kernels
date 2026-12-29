#pragma once

#include <vnni_iq/dispatcher.hpp>
#include "codebooks.hpp"

#include <bit>
#include <cmath>
#include <limits>

namespace reference {

inline double binary16(unsigned bits) {
    const auto exponent = (bits >> 10) & 31;
    const auto mantissa = bits & 1023;
    const double s = bits & 32768 ? -1 : 1;
    if (exponent == 31)
        return mantissa ? std::numeric_limits<double>::quiet_NaN()
                        : s * std::numeric_limits<double>::infinity();
    return s * std::ldexp(exponent ? 1024 + mantissa : mantissa,
                          exponent ? static_cast<int>(exponent) - 25 : -24);
}

// Read fields by bit position rather than using the library's word loads,
// expanded LUTs, integer dot product or scale conversion.
inline unsigned bits(const std::byte* p, unsigned start, unsigned width) {
    unsigned result = 0;
    for (unsigned i = 0; i < width; ++i) {
        const auto b = std::to_integer<unsigned>(p[(start + i) / 8]);
        result |= ((b >> ((start + i) % 8)) & 1) << i;
    }
    return result;
}

inline double weight(vnni_iq::Format format, const std::byte* p, unsigned i) {
    const unsigned g = i / 32;
    const unsigned k = (i / 8) % 4;
    const unsigned shift = 2 * (i % 8);
    if (format == vnni_iq::Format::iq2_xxs) {
        constexpr int magnitudes[] = {8, 25, 43};
        const unsigned start = g * 64;
        const auto code = vnni_iq::detail::iq2_codes[bits(p, start + 8 * k, 8)];
        const auto sign = bits(p, start + 32 + 7 * k, 7);
        const bool neg = i % 8 == 7 ? std::popcount(sign) % 2 : (sign >> (i % 8)) & 1;
        const auto scale = (0.5 + bits(p, start + 60, 4)) * 0.25;
        return (neg ? -scale : scale) * magnitudes[(code >> shift) & 3];
    }
    const auto header = 256 + g * 16;
    const auto index = bits(p, (i / 8) * 8, 8) + 256 * bits(p, header + 3 * k, 3);
    const int value = ((vnni_iq::detail::iq1_codes[index] >> shift) & 3) - 1;
    const auto delta = bits(p, header + 15, 1) ? -0.125 : 0.125;
    return (value + delta) * (1 + 2 * bits(p, header + 12, 3));
}

struct Result {
    double value = 0;
    double magnitude = 0;
};

inline Result dot(vnni_iq::Format f, const std::byte* row, std::span<const vnni_iq::Q8K> x) {
    Result r;
    for (const auto& block : x) {
        const auto d = binary16(bits(row, 0, 16));
        double subtotal = 0;
        for (unsigned i = 0; i < 256; ++i) {
            const auto w = weight(f, row + 2, i) * d;
            const auto a = static_cast<double>(block.d) * block.qs[i];
            subtotal += w * a;
        }
        r.value += subtotal;
        r.magnitude += std::abs(subtotal);
        row += block_bytes(f);
    }
    return r;
}

} // namespace reference
