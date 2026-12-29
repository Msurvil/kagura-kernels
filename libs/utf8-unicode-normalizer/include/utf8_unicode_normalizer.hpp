// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace utf8 {

enum class Backend { Auto, Scalar, AVX2 };

struct ValidationResult {
    bool valid;
    // Start of the first malformed sequence, or string_view::npos on success.
    std::size_t first_error_offset;
    constexpr bool operator==(const ValidationResult&) const = default;
};

[[nodiscard]] Backend active_backend() noexcept;
// Explicit AVX2 requests fall back to Scalar when unavailable.
[[nodiscard]] ValidationResult validate_utf8(std::string_view text,
                                             Backend backend = Backend::Auto) noexcept;

struct DecodeResult {
    char32_t codepoint;
    std::uint8_t width;
    bool valid;
};

// Decode one scalar. An error consumes one maximal subpart. Only empty input has width 0.
[[nodiscard]] DecodeResult decode_utf8(std::string_view text) noexcept;
// Returns the byte count, or zero without writing for a non-scalar value.
[[nodiscard]] std::size_t encode_utf8(char32_t codepoint, std::span<char, 4> out) noexcept;

namespace detail {

constexpr auto byte(char c) noexcept { return static_cast<unsigned char>(c); }

// Width is indexed by the five leading bits. Invalid leads have no meaning here.
inline constexpr std::array<std::uint8_t, 32> widths{
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 2,2,2,2,3,3,4,4
};
inline constexpr std::array<unsigned, 5> payload_masks{0, 127, 31, 15, 7};

// Four readable bytes, first scalar known valid. Discard unused low bits in one shift.
inline char32_t decode_four(const char* p, unsigned width) noexcept {
    const auto bits = ((byte(p[0]) & payload_masks[width]) << 18)
                    | ((byte(p[1]) & 63u) << 12)
                    | ((byte(p[2]) & 63u) << 6)
                    |  (byte(p[3]) & 63u);
    return static_cast<char32_t>(bits >> (6 * (4 - width)));
}

} // namespace detail

// Precondition: validated UTF-8. The hot loop has no branches on scalar width.
template<class Emit>
void for_each_codepoint(std::string_view text, Emit&& emit) {
    while (text.size() >= 4) {
        const auto width = detail::widths[detail::byte(text.front()) >> 3];
        emit(detail::decode_four(text.data(), width));
        text.remove_prefix(width);
    }
    while (!text.empty()) {
        const auto scalar = decode_utf8(text);
        emit(scalar.codepoint);
        text.remove_prefix(scalar.width);
    }
}

// Emits borrowed valid runs and one replacement per malformed maximal subpart.
template<class Emit>
void utf8_sanitize_lossy(std::string_view text, Emit&& emit) {
    while (!text.empty()) {
        const auto result = validate_utf8(text);
        if (result.valid) {
            emit(text);
            return;
        }
        if (result.first_error_offset != 0) {
            emit(text.substr(0, result.first_error_offset));
            text.remove_prefix(result.first_error_offset);
        }
        text.remove_prefix(decode_utf8(text).width);
        emit(std::string_view{"\xef\xbf\xbd"});
    }
}

[[nodiscard]] std::string utf8_sanitize_lossy(std::string_view text);

enum class TokenKind { Word, Contraction, Digits, CJK, Whitespace, Punctuation, Other };

namespace detail {

constexpr bool ascii_letter(unsigned c) noexcept {
    return (c | 32u) >= 'a' && (c | 32u) <= 'z';
}

inline constexpr auto ascii_kinds = [] {
    std::array<TokenKind, 128> kinds{};
    for (unsigned c = 0; c < kinds.size(); ++c) {
        if (ascii_letter(c)) kinds[c] = TokenKind::Word;
        else if (c >= '0' && c <= '9') kinds[c] = TokenKind::Digits;
        else if (c == ' ' || (c >= 9 && c <= 13)) kinds[c] = TokenKind::Whitespace;
        else if (c >= 33 && c <= 126) kinds[c] = TokenKind::Punctuation;
        else kinds[c] = TokenKind::Other;
    }
    return kinds;
}();

struct Part {
    TokenKind kind;
    std::size_t width;
};

Part classify_special(std::string_view text) noexcept;

} // namespace detail

// Emit either (string_view) or (TokenKind, string_view). All spans borrow text.
template<class Emit>
void pretokenize_scan(std::string_view text, Emit&& emit) {
    const auto deliver = [&](TokenKind kind, std::string_view span) {
        if constexpr (std::is_invocable_v<Emit&, TokenKind, std::string_view>) emit(kind, span);
        else emit(span);
    };
    std::size_t start = 0;
    TokenKind run = TokenKind::Other;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto c = detail::byte(text[pos]);
        const auto part = c < 128 && c != '\''
            ? detail::Part{detail::ascii_kinds[c], 1}
            : detail::classify_special(text.substr(pos));
        if (run != part.kind || run == TokenKind::Contraction) {
            if (pos != start) deliver(run, text.substr(start, pos - start));
            run = part.kind;
            start = pos;
        }
        pos += part.width;
    }
    if (start < text.size()) deliver(run, text.substr(start));
}

// GPT-2 byte alphabet. Retain the visible Latin-1 ranges and assign the gaps,
// in byte order, to U+0100 through U+0143.
inline constexpr auto byte_to_unicode = [] {
    std::array<char32_t, 256> table{};
    char32_t next = 0x100;
    for (unsigned b = 0; b < table.size(); ++b) {
        const bool visible = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
        table[b] = visible ? static_cast<char32_t>(b) : next++;
    }
    return table;
}();

class UnicodeToByteTable {
    // Pack the three disjoint codepoint ranges into 256 slots in increasing order.
    std::array<std::uint8_t, 256> bytes_{};
    static constexpr unsigned slot(char32_t cp) noexcept {
        if (cp >= 0x21 && cp <= 0x7e) return cp - 0x21;
        if (cp >= 0xa1 && cp <= 0xac) return cp - 0xa1 + 94;
        if (cp >= 0xae && cp <= 0x143) return cp - 0xae + 106;
        return 256;
    }
public:
    constexpr UnicodeToByteTable() noexcept {
        for (unsigned b = 0; b < bytes_.size(); ++b)
            bytes_[slot(byte_to_unicode[b])] = static_cast<std::uint8_t>(b);
    }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return bytes_.size(); }
    // Indexed by codepoint. -1 denotes a codepoint outside the alphabet.
    [[nodiscard]] constexpr int operator[](char32_t cp) const noexcept {
        const auto index = slot(cp);
        return index < size() ? bytes_[index] : -1;
    }
};

inline constexpr UnicodeToByteTable unicode_to_byte{};

} // namespace utf8
