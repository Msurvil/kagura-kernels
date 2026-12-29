// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(UTF8_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace utf8 {
namespace {

bool detect_avx2() noexcept {
#if !defined(UTF8_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include OS support for saving XMM/YMM state in this query.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#endif
}

enum class State : std::uint8_t { Done, One, Two, Three, E0, ED, F0, F4, Reject };

constexpr auto initial = [] {
    std::array<State, 256> table{};
    for (unsigned b = 0; b < table.size(); ++b) {
        if (b < 0x80) table[b] = State::Done;
        else if (b < 0xc2) table[b] = State::Reject;
        else if (b < 0xe0) table[b] = State::One;
        else if (b == 0xe0) table[b] = State::E0;
        else if (b == 0xed) table[b] = State::ED;
        else if (b < 0xf0) table[b] = State::Two;
        else if (b == 0xf0) table[b] = State::F0;
        else if (b < 0xf4) table[b] = State::Three;
        else if (b == 0xf4) table[b] = State::F4;
        else table[b] = State::Reject;
    }
    return table;
}();

struct Transition {
    unsigned char low, high;
    State next;
};

// Every input outside the inclusive range transitions to Reject.
constexpr Transition transitions[] = {
    {0, 0, State::Done},
    {0x80, 0xbf, State::Done}, {0x80, 0xbf, State::One}, {0x80, 0xbf, State::Two},
    {0xa0, 0xbf, State::One},  {0x80, 0x9f, State::One}, // E0, ED
    {0x90, 0xbf, State::Two},  {0x80, 0x8f, State::Two}  // F0, F4
};

struct Prefix {
    std::uint8_t width;
    bool valid;
};

// Nonempty input. Leave the first byte that cannot extend this prefix for the next call.
inline Prefix inspect(const char* p, std::size_t size) noexcept {
    State state = initial[detail::byte(*p)];
    if (state == State::Reject) return {1, false};
    std::uint8_t n = 1;
    while (state != State::Done) {
        if (n == size) return {n, false};
        const auto edge = transitions[static_cast<unsigned>(state)];
        const auto b = detail::byte(p[n]);
        if (b < edge.low || b > edge.high) return {n, false};
        state = edge.next;
        ++n;
    }
    return {n, true};
}

bool whitespace(char32_t c) noexcept {
    return c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a)
        || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

bool cjk(char32_t c) noexcept {
    return (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff)
        || (c >= 0x20000 && c <= 0x2ee5f) || (c >= 0x30000 && c <= 0x3347f)
        || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x2f800 && c <= 0x2fa1f)
        || c == 0x3005 || c == 0x3007 || (c >= 0x3041 && c <= 0x30fa)
        || (c >= 0x30fc && c <= 0x312f) || (c >= 0x31a0 && c <= 0x31bf)
        || (c >= 0x31f0 && c <= 0x31ff) || (c >= 0xff66 && c <= 0xff9f)
        || (c >= 0x1100 && c <= 0x11ff) || (c >= 0x3130 && c <= 0x318f)
        || (c >= 0xa960 && c <= 0xa97f) || (c >= 0xac00 && c <= 0xd7ff);
}

bool punctuation(char32_t c) noexcept {
    return c == 0xa1 || c == 0xab || c == 0xb7 || c == 0xbb || c == 0xbf
        || (c >= 0x2010 && c <= 0x2027) || (c >= 0x2030 && c <= 0x205e)
        || (c >= 0x2e00 && c <= 0x2e7f) || (c >= 0x3001 && c <= 0x303f)
        || c == 0x30fb || (c >= 0xfe10 && c <= 0xfe1f) || (c >= 0xfe30 && c <= 0xfe4f)
        || (c >= 0xff01 && c <= 0xff0f) || (c >= 0xff1a && c <= 0xff20)
        || (c >= 0xff3b && c <= 0xff40) || (c >= 0xff5b && c <= 0xff65);
}

// Match a suffix only at an ASCII word boundary, so 'test' keeps its opening quote.
std::size_t contraction_suffix(std::string_view s) noexcept {
    if (s.empty()) return 0;
    const auto a = detail::byte(s[0]) | 32u;
    std::size_t n = 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') n = 1;
    else if (s.size() >= 2) {
        const auto b = detail::byte(s[1]) | 32u;
        if (((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l')) n = 2;
    }
    if (n < s.size() && detail::ascii_letter(detail::byte(s[n]))) return 0;
    return n;
}

} // namespace

Backend active_backend() noexcept {
    static const auto selected = detect_avx2() ? Backend::AVX2 : Backend::Scalar;
    return selected;
}

ValidationResult detail::validate_scalar(std::string_view text) noexcept {
    std::size_t pos = 0;
    while (pos < text.size()) {
        if (byte(text[pos]) < 0x80) {
            ++pos;
            continue;
        }
        const auto part = inspect(text.data() + pos, text.size() - pos);
        if (!part.valid) return {false, pos};
        pos += part.width;
    }
    return {true, std::string_view::npos};
}

ValidationResult validate_utf8(std::string_view text, Backend backend) noexcept {
#if defined(UTF8_HAS_AVX2)
    if (backend != Backend::Scalar && active_backend() == Backend::AVX2)
        return detail::validate_avx2(text);
#else
    (void)backend;
#endif
    return detail::validate_scalar(text);
}

DecodeResult decode_utf8(std::string_view text) noexcept {
    if (text.empty()) return {0, 0, false};
    const auto first = detail::byte(text.front());
    if (first < 128) return {first, 1, true};
    const auto part = inspect(text.data(), text.size());
    if (!part.valid) return {0xfffd, part.width, false};
    if (text.size() >= 4) return {detail::decode_four(text.data(), part.width), part.width, true};
    char32_t cp = first & detail::payload_masks[part.width];
    for (unsigned i = 1; i < part.width; ++i)
        cp = (cp << 6) | (detail::byte(text[i]) & 63u);
    return {cp, part.width, true};
}

std::size_t encode_utf8(char32_t cp, std::span<char, 4> out) noexcept {
    if (cp < 0x80) {
        out[0] = static_cast<char>(cp);
        return 1;
    }
    if ((cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) return 0;
    const unsigned n = cp < 0x800 ? 2 : (cp < 0x10000 ? 3 : 4);
    for (unsigned i = n - 1; i > 0; --i) {
        out[i] = static_cast<char>(0x80 | (cp & 63));
        cp >>= 6;
    }
    out[0] = static_cast<char>((0xffu << (8 - n)) | cp);
    return n;
}

std::string utf8_sanitize_lossy(std::string_view text) {
    std::string result;
    result.reserve(text.size());
    utf8_sanitize_lossy(text, [&](std::string_view part) { result.append(part); });
    return result;
}

detail::Part detail::classify_special(std::string_view text) noexcept {
    const auto [cp, width, valid] = decode_utf8(text);
    if (!valid) return {TokenKind::Other, width};
    if (cp == '\'' || cp == 0x2019) {
        const auto suffix = contraction_suffix(text.substr(width));
        if (suffix != 0) return {TokenKind::Contraction, width + suffix};
        return {TokenKind::Punctuation, width};
    }
    if (whitespace(cp)) return {TokenKind::Whitespace, width};
    if (cjk(cp)) return {TokenKind::CJK, width};
    if (punctuation(cp)) return {TokenKind::Punctuation, width};
    return {TokenKind::Other, width};
}

} // namespace utf8
