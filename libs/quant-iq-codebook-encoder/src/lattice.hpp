#pragma once

#include <iq/codec.hpp>

#include <array>
#include <bit>
#include <cstdint>

namespace iq::detail {

// A support is an eight-bit lane mask. Each cyclic orbit has a fixed order.
inline constexpr auto ternary_masks = [] {
    std::array<std::uint8_t, 48> masks{};
    unsigned pos = 0;
    auto orbit = [&](std::uint8_t seed, int count) {
        for (int r = 0; r < count; ++r) {
            masks[pos++] = std::rotl(seed, r);
        }
    };
    orbit(0x01, 8);
    orbit(0x03, 8);
    orbit(0x11, 4);
    orbit(0x0b, 8);
    orbit(0x25, 8);
    orbit(0x33, 4);
    orbit(0xf4, 8);
    return masks;
}();

// Set bits raise the magnitude from one to three. Each lane is raised in
// four of the sixteen patterns.
inline constexpr auto quaternary_masks = [] {
    std::array<std::uint8_t, 16> masks{};
    for (unsigned i = 0; i < 8; ++i) {
        masks[1 + i] = static_cast<std::uint8_t>(1u << i);
    }
    for (unsigned i = 0; i < 4; ++i) {
        masks[9 + i] = std::rotl(std::uint8_t{0x0b}, static_cast<int>(2 * i));
    }
    masks[13] = 0x55;
    masks[14] = 0x0f;
    masks[15] = 0xf0;
    return masks;
}();

// The lowest occupied lane is positive in the base table. Each successive
// occupied lane consumes a low-to-high bit of the offset within its support.
inline constexpr auto offsets = [] {
    std::array<unsigned, ternary_masks.size() + 1> result{};
    for (unsigned i = 0; i < ternary_masks.size(); ++i) {
        result[i + 1] = result[i] + (1u << (std::popcount(ternary_masks[i]) - 1));
    }
    return result;
}();
static_assert(offsets.back() == 256);

inline constexpr auto ternary_book = [] {
    std::array<vector8, 256> table{};
    for (unsigned p = 0; p < ternary_masks.size(); ++p) {
        for (unsigned i = offsets[p]; i < offsets[p + 1]; ++i) {
            unsigned bits = (i - offsets[p]) << 1;
            for (unsigned k = 0; k < vector_size; ++k) {
                if (ternary_masks[p] & (1u << k)) {
                    table[i][k] = (bits & 1u) ? -1 : 1;
                    bits >>= 1;
                }
            }
        }
    }
    return table;
}();

// The low four bits select magnitudes, the high four encode relative signs
// between lanes k and k+4. A sign pattern negates both members of each pair.
inline constexpr auto quaternary_book = [] {
    std::array<vector8, 256> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        for (unsigned k = 0; k < vector_size; ++k) {
            const int mag = (quaternary_masks[i & 15] & (1u << k)) ? 3 : 1;
            table[i][k] = static_cast<std::int8_t>(k >= 4 && (i & (1u << k)) ? -mag : mag);
        }
    }
    return table;
}();

struct symbol {
    std::uint8_t index;
    std::uint8_t signs;
};

template<format F>
inline symbol assign_signs(unsigned pattern, unsigned negative) noexcept {
    if constexpr (F == format::ternary) {
        unsigned mask = ternary_masks[pattern];
        const unsigned sign = (negative >> std::countr_zero(mask)) & 1;
        unsigned offset = 0;
        for (unsigned shift = 0; (mask &= mask - 1) != 0; ++shift) {
            offset |= (((negative >> std::countr_zero(mask)) ^ sign) & 1) << shift;
        }
        return {static_cast<std::uint8_t>(offsets[pattern] + offset),
                static_cast<std::uint8_t>(sign)};
    } else {
        const unsigned relative = ((negative << 4) ^ negative) & 0xf0;
        return {static_cast<std::uint8_t>(pattern | relative),
                static_cast<std::uint8_t>(negative & 15)};
    }
}

template<format F>
inline vector8 expand(symbol s) noexcept {
    if constexpr (F == format::ternary) {
        auto v = ternary_book[s.index];
        if (s.signs & 1) {
            for (auto& lane : v) {
                lane = static_cast<std::int8_t>(-lane);
            }
        }
        return v;
    } else {
        auto v = quaternary_book[s.index];
        for (unsigned k = 0; k < vector_size; ++k) {
            if ((s.signs >> (k % 4)) & 1) {
                v[k] = static_cast<std::int8_t>(-v[k]);
            }
        }
        return v;
    }
}

} // namespace iq::detail
