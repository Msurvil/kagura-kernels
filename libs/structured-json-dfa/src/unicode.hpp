// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

namespace structured_json_dfa::detail {

enum class Encoding : std::uint8_t {
    plain, escape, hex, pair_slash, pair_u, low, utf2, utf3, utf4
};
enum class Result { error, more, scalar, close };

inline int hex_digit(std::uint8_t b) noexcept {
    if (b >= '0' && b <= '9') return b - '0';
    if (b >= 'a' && b <= 'f') return b - 'a' + 10;
    if (b >= 'A' && b <= 'F') return b - 'A' + 10;
    return -1;
}

// Decode one byte inside a quoted string. Return a scalar in d.partial.
// Reject impossible prefixes immediately, including overlong UTF-8, surrogate
// scalars, and incomplete pairs that can no longer form a valid escape.
inline Result decode(Decoder& d, std::uint8_t b) noexcept {
    using enum Encoding;
    switch (d.encoding) {
    case plain:
        if (b < 0x20) return Result::error;
        if (b == '"') return Result::close;
        if (b == '\\') {
            d.encoding = escape;
            return Result::more;
        }
        if (b < 0x80) {
            d.partial = b;
            return Result::scalar;
        }
        if (b < 0xc2 || b > 0xf4) return Result::error;
        if (b < 0xe0) d = {b & 31u, 0, 1, utf2};
        else if (b < 0xf0) d = {b & 15u, 0, 2, utf3};
        else d = {b & 7u, 0, 3, utf4};
        return Result::more;
    case utf2:
    case utf3:
    case utf4:
        if ((b & 0xc0u) != 0x80u) return Result::error;
        d.partial = (d.partial << 6) | (b & 63u);
        --d.remaining;
        if (d.encoding == utf3 && d.remaining == 1 &&
            (d.partial < 32 || (d.partial >= 0x360 && d.partial < 0x380)))
            return Result::error;
        if (d.encoding == utf4 && d.remaining == 2 &&
            (d.partial < 16 || d.partial > 0x10f))
            return Result::error;
        if (d.remaining != 0) return Result::more;
        d.encoding = plain;
        return Result::scalar;
    case escape:
        d.encoding = plain;
        switch (b) {
        case '"': case '\\': case '/': d.partial = b; break;
        case 'b': d.partial = '\b'; break;
        case 'f': d.partial = '\f'; break;
        case 'n': d.partial = '\n'; break;
        case 'r': d.partial = '\r'; break;
        case 't': d.partial = '\t'; break;
        case 'u':
            d = {0, 0, 4, hex};
            return Result::more;
        default: return Result::error;
        }
        return Result::scalar;
    case pair_slash:
        if (b != '\\') return Result::error;
        d.encoding = pair_u;
        return Result::more;
    case pair_u:
        if (b != 'u') return Result::error;
        d = {0, d.high, 4, low};
        return Result::more;
    case hex:
    case low: {
        const int n = hex_digit(b);
        if (n < 0) return Result::error;
        d.partial = (d.partial << 4) | static_cast<unsigned>(n);
        --d.remaining;
        if (d.encoding == low && d.remaining == 3 && n != 13) return Result::error;
        if (d.remaining == 2) {
            const bool low_prefix = d.partial >= 0xdc && d.partial <= 0xdf;
            if (low_prefix != (d.encoding == low)) return Result::error;
        }
        if (d.remaining != 0) return Result::more;
        if (d.encoding == low) {
            d.partial = 0x10000u + (d.high - 0xd800u) * 1024u + (d.partial - 0xdc00u);
        } else if (d.partial >= 0xd800 && d.partial <= 0xdbff) {
            d.high = static_cast<std::uint16_t>(d.partial);
            d.encoding = pair_slash;
            return Result::more;
        }
        d.encoding = plain;
        return Result::scalar;
    }
    }
    return Result::error;
}

// Can this unfinished byte sequence still spell the requested scalar?
inline bool can_match(const Decoder& d, char32_t c) noexcept {
    using enum Encoding;
    switch (d.encoding) {
    case utf2: case utf3: case utf4: {
        const auto width = c < 0x80 ? plain : c < 0x800 ? utf2 : c < 0x10000 ? utf3 : utf4;
        return width == d.encoding && (c >> (6 * d.remaining)) == d.partial;
    }
    case hex: {
        const auto unit = c < 0x10000 ? c : 0xd800u + ((c - 0x10000u) >> 10);
        return (unit >> (4 * d.remaining)) == d.partial;
    }
    case pair_slash: case pair_u: case low:
        if (c < 0x10000 || 0xd800u + ((c - 0x10000u) >> 10) != d.high) return false;
        return d.encoding != low || ((0xdc00u + (c & 1023u)) >> (4 * d.remaining)) == d.partial;
    case escape: case plain:
        return true;
    }
    return false;
}

} // namespace structured_json_dfa::detail
