// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <bit>
#include <charconv>
#include <functional>
#include <limits>
#include <system_error>

#if defined(JSON_ARENA_X86) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace json_arena {
namespace {
using namespace detail;

#ifdef JSON_ARENA_X86
bool cpu_has_avx2() noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int osxsave_avx = (1 << 27) | (1 << 28);
    if ((regs[2] & osxsave_avx) != osxsave_avx || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}
#endif

constexpr int eof = -1;
constexpr int atom = -2;
constexpr std::uint32_t no_parent = UINT32_MAX;

bool digit(char ch) noexcept { return ch >= '0' && ch <= '9'; }

template<bool simd>
class Parser {
public:
    Parser(std::string_view input, std::vector<TapeNode>& nodes, std::string& strings)
        : input_(input), nodes_(nodes), strings_(strings) {}

    ParseError run(std::size_t max_depth);

private:
    std::string_view input_;
    std::vector<TapeNode>& nodes_;
    std::string& strings_;
    std::size_t pos_ = 0;
    ParseError error_{};

#ifdef JSON_ARENA_X86
    Block block_{};
    std::size_t limit_ = 0;

    // The cursor only moves forward. Each complete block is classified once.
    bool have_block() noexcept {
        if (pos_ < limit_) return true;
        if (input_.size() - pos_ < 32) return false;
        block_ = scan32(input_.data() + pos_);
        limit_ = pos_ + 32;
        return true;
    }
    std::uint32_t remaining() const noexcept {
        return UINT32_MAX << (32 - (limit_ - pos_));
    }
#endif

    // Skip exactly the four JSON spaces. Leave punctuation unconsumed.
    int token() noexcept {
#ifdef JSON_ARENA_X86
        if constexpr (simd) {
            while (have_block()) {
                const auto bits = ~block_.spaces & remaining();
                pos_ = limit_ - 32 + static_cast<unsigned>(std::countr_zero(bits));
                if (bits != 0) {
                    const auto first = bits & (0u - bits);
                    return (block_.punctuation & first) ? input_[pos_] : atom;
                }
            }
        }
#endif
        while (pos_ < input_.size()) {
            switch (const char ch = input_[pos_]) {
            case ' ': case '\t': case '\n': case '\r': ++pos_; break;
            case '{': case '}': case '[': case ']': case ':': case ',': case '"': return ch;
            default: return atom;
            }
        }
        return eof;
    }

    void skip_ascii() noexcept {
#ifdef JSON_ARENA_X86
        if constexpr (simd) {
            while (have_block()) {
                const auto bits = block_.special & remaining();
                pos_ = limit_ - 32 + static_cast<unsigned>(std::countr_zero(bits));
                if (bits != 0) return;
            }
        }
#endif
        while (pos_ < input_.size()) {
            const auto ch = static_cast<unsigned char>(input_[pos_]);
            if (ch < 0x20 || ch >= 0x80 || ch == '"' || ch == '\\') break;
            ++pos_;
        }
    }

    bool fail(ErrorCode code, std::size_t where) noexcept {
        error_ = {code, where};
        return false;
    }
    std::uint32_t index() const noexcept { return static_cast<std::uint32_t>(nodes_.size()); }
    void push(Type type, std::uint64_t bits) {
        nodes_.push_back({type, index() + 1, bits});
    }

    bool hex4(std::uint32_t& code);
    bool unicode();
    bool utf8();
    bool string();
    bool literal(std::string_view word, Type type, std::uint64_t value);
    bool number();
    bool scalar(int t);
    bool key(int& t);
};

void encode_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7f) {
        out += static_cast<char>(cp);
        return;
    }
    if (cp <= 0x7ff) {
        out += static_cast<char>(0xc0 | (cp >> 6));
    } else {
        if (cp <= 0xffff) {
            out += static_cast<char>(0xe0 | (cp >> 12));
        } else {
            out += static_cast<char>(0xf0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 63));
        }
        out += static_cast<char>(0x80 | ((cp >> 6) & 63));
    }
    out += static_cast<char>(0x80 | (cp & 63));
}

template<bool simd>
bool Parser<simd>::hex4(std::uint32_t& code) {
    code = 0;
    for (int i = 0; i < 4; ++i) {
        if (pos_ == input_.size()) return fail(ErrorCode::InvalidUnicodeEscape, pos_);
        const char ch = input_[pos_];
        code <<= 4;
        if (digit(ch)) code |= static_cast<unsigned>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') code |= static_cast<unsigned>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') code |= static_cast<unsigned>(ch - 'A' + 10);
        else return fail(ErrorCode::InvalidUnicodeEscape, pos_);
        ++pos_;
    }
    return true;
}

template<bool simd>
bool Parser<simd>::unicode() {
    const auto escape = pos_ - 2;
    std::uint32_t cp;
    if (!hex4(cp)) return false;
    if (cp >= 0xdc00 && cp <= 0xdfff) return fail(ErrorCode::InvalidSurrogate, escape);
    if (cp >= 0xd800 && cp <= 0xdbff) {
        const auto second = pos_;
        if (input_.size() - pos_ < 2 || input_[pos_] != '\\' || input_[pos_ + 1] != 'u')
            return fail(ErrorCode::InvalidSurrogate, escape);
        pos_ += 2;
        std::uint32_t lo;
        if (!hex4(lo)) return false;
        if (lo < 0xdc00 || lo > 0xdfff) return fail(ErrorCode::InvalidSurrogate, second);
        cp = 0x10000 + ((cp - 0xd800) << 10) + lo - 0xdc00;
    }
    encode_utf8(strings_, cp);
    return true;
}

// Validate UTF-8 in situ. The second byte bounds exclude overlong encodings,
// surrogate code points and values above U+10FFFF.
template<bool simd>
bool Parser<simd>::utf8() {
    const auto lead = static_cast<unsigned char>(input_[pos_]);
    if (lead < 0xc2 || lead > 0xf4) return fail(ErrorCode::InvalidUtf8, pos_);
    ++pos_;
    const int count = lead <= 0xdf ? 1 : lead <= 0xef ? 2 : 3;
    unsigned lo = lead == 0xe0 ? 0xa0u : lead == 0xf0 ? 0x90u : 0x80u;
    unsigned hi = lead == 0xed ? 0x9fu : lead == 0xf4 ? 0x8fu : 0xbfu;
    for (int i = 0; i < count; ++i) {
        if (pos_ == input_.size()) return fail(ErrorCode::InvalidUtf8, pos_);
        const auto byte = static_cast<unsigned char>(input_[pos_]);
        if (byte < lo || byte > hi) return fail(ErrorCode::InvalidUtf8, pos_);
        ++pos_;
        lo = 0x80;
        hi = 0xbf;
    }
    return true;
}

template<bool simd>
bool Parser<simd>::string() {
    const auto offset = static_cast<std::uint32_t>(strings_.size());
    auto start = ++pos_;
    for (;;) {
        skip_ascii();
        if (pos_ == input_.size()) return fail(ErrorCode::UnterminatedString, pos_);
        const auto ch = static_cast<unsigned char>(input_[pos_]);
        if (ch >= 0x80) {
            if (!utf8()) return false;
            continue; // Include raw UTF-8 in the next bulk append.
        }
        if (ch < 0x20) return fail(ErrorCode::UnescapedControl, pos_);
        strings_.append(input_.data() + start, pos_ - start);
        ++pos_;
        if (ch == '"') {
            push(Type::String, pack(offset, static_cast<std::uint32_t>(strings_.size() - offset)));
            return true;
        }
        if (pos_ == input_.size()) return fail(ErrorCode::InvalidEscape, pos_);
        switch (const char esc = input_[pos_++]) {
        case '"': case '\\': case '/': strings_ += esc; break;
        case 'b': strings_ += '\b'; break;
        case 'f': strings_ += '\f'; break;
        case 'n': strings_ += '\n'; break;
        case 'r': strings_ += '\r'; break;
        case 't': strings_ += '\t'; break;
        case 'u': if (!unicode()) return false; break;
        default: return fail(ErrorCode::InvalidEscape, pos_ - 1);
        }
        start = pos_;
    }
}

template<bool simd>
bool Parser<simd>::literal(std::string_view word, Type type, std::uint64_t value) {
    for (const char ch : word) {
        if (pos_ == input_.size() || input_[pos_] != ch)
            return fail(ErrorCode::InvalidLiteral, pos_);
        ++pos_;
    }
    push(type, value);
    return true;
}

template<bool simd>
bool Parser<simd>::number() {
    const auto start = pos_;
    if (input_[pos_] == '-') ++pos_;
    const auto has_digit = [&] { return pos_ < input_.size() && digit(input_[pos_]); };
    if (!has_digit()) return fail(ErrorCode::InvalidNumber, pos_);
    if (input_[pos_] == '0') {
        ++pos_;
        if (has_digit()) return fail(ErrorCode::LeadingZero, pos_);
    } else {
        do { ++pos_; } while (has_digit());
    }
    bool integral = true;
    if (pos_ < input_.size() && input_[pos_] == '.') {
        ++pos_;
        if (!has_digit()) return fail(ErrorCode::InvalidNumber, pos_);
        do { ++pos_; } while (has_digit());
        integral = false;
    }
    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
        ++pos_;
        if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) ++pos_;
        if (!has_digit()) return fail(ErrorCode::InvalidNumber, pos_);
        do { ++pos_; } while (has_digit());
        integral = false;
    }

    const char* first = input_.data() + start;
    const char* last = input_.data() + pos_;
    if (integral) {
        std::int64_t i;
        const auto r = std::from_chars(first, last, i);
        if (r.ec == std::errc{} && r.ptr == last) {
            push(Type::Int64, std::bit_cast<std::uint64_t>(i));
            return true;
        }
    }
    double d;
    const auto r = std::from_chars(first, last, d, std::chars_format::general);
    if (r.ec != std::errc{} || r.ptr != last)
        return fail(ErrorCode::NumberOutOfRange, start);
    push(Type::Double, std::bit_cast<std::uint64_t>(d));
    return true;
}

template<bool simd>
bool Parser<simd>::scalar(int t) {
    if (t == eof) return fail(ErrorCode::UnexpectedEnd, pos_);
    switch (const char ch = input_[pos_]) {
    case '"': return string();
    case 'n': return literal("null", Type::Null, 0);
    case 't': return literal("true", Type::Bool, 1);
    case 'f': return literal("false", Type::Bool, 0);
    default:
        if (ch == '-' || digit(ch)) return number();
        return fail(ErrorCode::UnexpectedToken, pos_);
    }
}

template<bool simd>
bool Parser<simd>::key(int& t) {
    if (t != '"') return fail(ErrorCode::ExpectedKey, pos_);
    if (!string()) return false;
    if (token() != ':') return fail(ErrorCode::ExpectedColon, pos_);
    ++pos_;
    t = token();
    return true;
}

template<bool simd>
ParseError Parser<simd>::run(std::size_t max_depth) {
    std::uint32_t parent = no_parent;
    std::size_t depth = 0;
    int t = token();
    for (;;) {
        if (parent != no_parent) ++nodes_[parent].payload; // low half is the count
        if (t == '[' || t == '{') {
            if (depth == max_depth) return {ErrorCode::DepthExceeded, pos_};
            const bool object = t == '{';
            const auto container = index();
            push(object ? Type::Object : Type::Array, pack(0, parent));
            parent = container;
            ++depth;
            ++pos_;
            t = token();
            if (t != (object ? '}' : ']')) {
                if (object && !key(t)) return error_;
                continue;
            }
        } else if (!scalar(t)) {
            return error_;
        }

        // Unwind completed subtrees through parent links, without a call stack.
        while (parent != no_parent) {
            auto& node = nodes_[parent];
            const bool object = node.type == Type::Object;
            const int close = object ? '}' : ']';
            t = token();
            if (t == close) {
                node.next = index();
                parent = high(node.payload);
                --depth;
                ++pos_;
                continue;
            }
            if (t != ',') return {ErrorCode::ExpectedCommaOrEnd, pos_};
            ++pos_;
            t = token();
            if (t == close) return {ErrorCode::TrailingComma, pos_};
            if (object && !key(t)) return error_;
            break;
        }
        if (parent == no_parent) {
            if (token() != eof) return {ErrorCode::TrailingGarbage, pos_};
            return {};
        }
    }
}
} // namespace

Backend resolve_backend(Backend requested) noexcept {
#ifdef JSON_ARENA_X86
    static const bool has_avx2 = cpu_has_avx2();
    if (requested != Backend::Scalar && has_avx2) return Backend::AVX2;
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

ParseError JsonTape::parse(std::string_view input, ParseOptions options) {
    // The caller can reparse a decoded string (e.g. tool arguments) in place.
    // Only an input borrowed from this arena needs a temporary copy.
    std::string preserved;
    constexpr std::less<const char*> before;
    if (!input.empty() && !strings_.empty() &&
        !before(input.data(), strings_.data()) &&
        before(input.data(), strings_.data() + strings_.size())) {
        preserved.assign(input);
        input = preserved;
    }
    nodes_.clear();
    strings_.clear();
    if (input.size() > std::numeric_limits<std::uint32_t>::max())
        return {ErrorCode::InputTooLarge, UINT32_MAX};

    // Decoding never increases the byte count. Dense arrays may grow the node
    // vector geometrically. All links are indices, so growth cannot break them.
    strings_.reserve(input.size());
    nodes_.reserve(input.size() / 16 + 1);
    ParseError error;
#ifdef JSON_ARENA_X86
    if (resolve_backend(options.backend) == Backend::AVX2)
        error = Parser<true>(input, nodes_, strings_).run(options.max_depth);
    else
#endif
        error = Parser<false>(input, nodes_, strings_).run(options.max_depth);
    if (error) {
        nodes_.clear();
        strings_.clear();
    }
    return error;
}

ParseResult parse(std::string_view input, ParseOptions options) {
    ParseResult result;
    result.error = result.tape.parse(input, options);
    return result;
}
} // namespace json_arena
