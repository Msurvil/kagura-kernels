#include "train_jsonl/json.hpp"

#include <bit>
#include <charconv>
#include <cstring>
#include <system_error>

#if !defined(TRAIN_JSONL_PORTABLE_SCAN) && (defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define TRAIN_JSONL_SSE2 1
#endif

namespace train_jsonl {
namespace {

bool ordinary(unsigned char c) noexcept {
    return c >= 0x20 && c < 0x80 && c != '"' && c != '\\';
}

// Stop at a quote, escape, control byte or non-ASCII byte. Never read padding.
std::size_t ascii_end(std::string_view s, std::size_t i) noexcept {
#ifdef TRAIN_JSONL_SSE2
    const auto quote = _mm_set1_epi8('"');
    const auto slash = _mm_set1_epi8('\\');
    const auto space = _mm_set1_epi8(' ');
    while (s.size() - i >= 16) {
        const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data() + i));
        const auto delim = _mm_or_si128(_mm_cmpeq_epi8(v, quote), _mm_cmpeq_epi8(v, slash));
        // A high bit also compares below space in a signed byte lane.
        const auto mask = static_cast<unsigned>(_mm_movemask_epi8(
            _mm_or_si128(delim, _mm_cmplt_epi8(v, space))));
        if (mask) return i + std::countr_zero(mask);
        i += 16;
    }
#else
    constexpr std::uint64_t ones = 0x0101010101010101ULL;
    constexpr auto high = ones * 0x80;
    while (s.size() - i >= 8) {
        std::uint64_t word;
        std::memcpy(&word, s.data() + i, sizeof(word));
        const auto q = word ^ (ones * '"');
        const auto b = word ^ (ones * '\\');
        if ((word | (word - 0x20 * ones) | (q - ones) | (b - ones)) & high) break;
        i += 8;
    }
#endif
    while (i < s.size() && ordinary(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}

bool digit(char c) noexcept { return c >= '0' && c <= '9'; }

struct Reader {
    std::string_view s;
    std::size_t i = 0;
    ParseError error{};

    bool fail(JsonError code) noexcept {
        error = {i == s.size() ? JsonError::unexpected_end : code, i};
        return false;
    }
    bool take(char c) noexcept {
        if (i == s.size() || s[i] != c) return false;
        ++i;
        return true;
    }
    void space() noexcept {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    bool literal(std::string_view value) noexcept {
        for (char c : value) {
            if (!take(c)) return fail(JsonError::invalid_literal);
        }
        return true;
    }
    bool digits() noexcept {
        if (i == s.size() || !digit(s[i])) return fail(JsonError::invalid_number);
        do { ++i; } while (i < s.size() && digit(s[i]));
        return true;
    }
    bool number() noexcept {
        take('-');
        if (take('0')) {
            if (i < s.size() && digit(s[i])) return fail(JsonError::invalid_number);
        } else if (!digits()) return false;
        if (take('.') && !digits()) return false;
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            if (!digits()) return false;
        }
        return true;
    }
    bool hex4(unsigned& u) noexcept {
        u = 0;
        for (int n = 0; n < 4; ++n) {
            if (i == s.size()) return fail(JsonError::invalid_escape);
            const char c = s[i];
            u <<= 4;
            if (digit(c)) u |= c - '0';
            else if (c >= 'a' && c <= 'f') u |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') u |= c - 'A' + 10;
            else return fail(JsonError::invalid_escape);
            ++i;
        }
        return true;
    }
    // Entry just after the backslash. Return one Unicode scalar.
    bool escape(unsigned& u) noexcept {
        if (i == s.size()) return fail(JsonError::invalid_escape);
        switch (s[i++]) {
        case '"': case '\\': case '/': u = s[i - 1]; return true;
        case 'b': u = '\b'; return true;
        case 'f': u = '\f'; return true;
        case 'n': u = '\n'; return true;
        case 'r': u = '\r'; return true;
        case 't': u = '\t'; return true;
        case 'u': break;
        default: --i; return fail(JsonError::invalid_escape);
        }
        if (!hex4(u)) return false;
        if (u < 0xd800 || u > 0xdfff) return true;
        if (u >= 0xdc00) {
            i -= 4;
            return fail(JsonError::invalid_surrogate);
        }
        if (!take('\\') || !take('u')) return fail(JsonError::invalid_surrogate);
        unsigned low;
        if (!hex4(low)) return false;
        if (low < 0xdc00 || low > 0xdfff) {
            i -= 4;
            return fail(JsonError::invalid_surrogate);
        }
        u = 0x10000 + ((u - 0xd800) << 10) + low - 0xdc00;
        return true;
    }
    bool utf8() noexcept {
        const auto lead = static_cast<unsigned char>(s[i]);
        if (lead < 0xc2 || lead > 0xf4) return fail(JsonError::invalid_utf8);
        ++i;
        const int extra = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        for (int j = 0; j < extra; ++j) {
            if (i == s.size()) return fail(JsonError::invalid_utf8);
            const auto c = static_cast<unsigned char>(s[i]);
            if ((c & 0xc0) != 0x80) return fail(JsonError::invalid_utf8);
            if (j == 0 && ((lead == 0xe0 && c < 0xa0) || (lead == 0xed && c >= 0xa0)
                       || (lead == 0xf0 && c < 0x90) || (lead == 0xf4 && c >= 0x90)))
                return fail(JsonError::invalid_utf8);
            ++i;
        }
        return true;
    }
    bool string(std::size_t& chars) noexcept {
        ++i; // opening quote
        chars = 0;
        for (;;) {
            const auto start = i;
            i = ascii_end(s, i);
            chars += i - start;
            if (i == s.size()) return fail(JsonError::unexpected_end);
            if (take('"')) return true;
            if (take('\\')) {
                unsigned scalar;
                if (!escape(scalar)) return false;
            } else if (static_cast<unsigned char>(s[i]) < 0x20) {
                return fail(JsonError::control_character);
            } else if (!utf8()) return false;
            ++chars;
        }
    }
};

std::size_t encode(unsigned u, char* dst) noexcept {
    if (u < 128) {
        dst[0] = static_cast<char>(u);
        return 1;
    }
    const int n = u < 0x800 ? 2 : u < 0x10000 ? 3 : 4;
    for (int i = n - 1; i > 0; --i) {
        dst[i] = static_cast<char>(0x80 | (u & 63));
        u >>= 6;
    }
    dst[0] = static_cast<char>((n == 2 ? 0xc0 : n == 3 ? 0xe0 : 0xf0) | u);
    return static_cast<std::size_t>(n);
}

// Decode validated keys and strings in runs. Lookup needs no temporary string.
template<class Emit>
bool visit_string(std::string_view raw, Emit emit) {
    Reader r{raw.substr(1, raw.size() - 2)};
    while (r.i < r.s.size()) {
        const auto slash = r.s.find('\\', r.i);
        if (slash == std::string_view::npos) return emit(r.s.substr(r.i));
        if (!emit(r.s.substr(r.i, slash - r.i))) return false;
        r.i = slash + 1;
        unsigned u;
        if (!r.escape(u)) return false;
        char buf[4];
        if (!emit(std::string_view(buf, encode(u, buf)))) return false;
    }
    return true;
}

bool matches(std::string_view raw, std::string_view text) noexcept {
    if (raw.size() < 2 || raw.size() - 2 < text.size()) return false;
    if (raw.size() - 2 == text.size()) {
        const auto inner = raw.substr(1, text.size());
        return inner == text && inner.find('\\') == std::string_view::npos;
    }
    return visit_string(raw, [&text](std::string_view part) {
        if (!text.starts_with(part)) return false;
        text.remove_prefix(part.size());
        return true;
    }) && text.empty();
}

} // namespace

std::string_view JsonValue::raw() const noexcept {
    return node_ ? text_.substr(node_->begin, node_->end - node_->begin) : std::string_view{};
}
std::string_view JsonValue::raw_key() const noexcept {
    return node_ ? text_.substr(node_->key_begin, node_->key_end - node_->key_begin) : std::string_view{};
}
bool JsonValue::equals(std::string_view text) const noexcept {
    return kind() == Kind::string && matches(raw(), text);
}
bool JsonValue::key_equals(std::string_view text) const noexcept {
    return matches(raw_key(), text);
}
JsonValue JsonValue::get(std::string_view key) const noexcept {
    if (kind() == Kind::object) {
        for (auto member : *this) {
            if (member.key_equals(key)) return member;
        }
    }
    return {};
}
bool JsonValue::decode(std::string& output) const {
    if (kind() != Kind::string) return false;
    output.clear();
    return visit_string(raw(), [&output](std::string_view part) {
        output.append(part);
        return true;
    });
}
bool JsonValue::as_uint64(std::uint64_t& output) const noexcept {
    if (kind() != Kind::number) return false;
    const auto s = raw();
    std::uint64_t value;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), value);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size()) return false;
    output = value;
    return true;
}

void JsonParser::reserve(std::size_t values, std::size_t depth) {
    nodes_.reserve(values);
    parents_.reserve(depth);
}

JsonValue JsonParser::parse(std::string_view text) {
    nodes_.clear();
    parents_.clear();
    error_ = {};
    Reader r{text};
    auto reject = [&](JsonError code) -> JsonValue {
        if (r.error.code == JsonError::none) r.fail(code);
        error_ = r.error;
        return {};
    };
    r.space();
    for (;;) {
        std::size_t key_begin = 0, key_end = 0;
        if (!parents_.empty() && nodes_[parents_.back()].kind == Kind::object) {
            if (r.i == text.size() || text[r.i] != '"') return reject(JsonError::expected_key);
            key_begin = r.i;
            std::size_t ignored;
            if (!r.string(ignored)) return reject(JsonError::invalid_escape);
            key_end = r.i;
            r.space();
            if (!r.take(':')) return reject(JsonError::expected_colon);
            r.space();
        }

        if (r.i == text.size()) return reject(JsonError::unexpected_end);
        detail::Node node{r.i, 0, key_begin, key_end, 1, 0, Kind::missing};
        const char first = text[r.i];
        if (first == '{' || first == '[') {
            node.kind = first == '{' ? Kind::object : Kind::array;
            ++r.i;
            r.space();
            if (!r.take(first == '{' ? '}' : ']')) {
                parents_.push_back(nodes_.size());
                nodes_.push_back(node);
                continue;
            }
        } else if (first == '"') {
            node.kind = Kind::string;
            if (!r.string(node.chars)) return reject(JsonError::invalid_escape);
        } else if (first == 'n' || first == 't' || first == 'f') {
            node.kind = first == 'n' ? Kind::null : Kind::boolean;
            if (!r.literal(first == 'n' ? "null" : first == 't' ? "true" : "false"))
                return reject(JsonError::invalid_literal);
        } else if (first == '-' || digit(first)) {
            node.kind = Kind::number;
            if (!r.number()) return reject(JsonError::invalid_number);
        } else return reject(JsonError::expected_value);
        node.end = r.i;
        nodes_.push_back(node);

        // Attach a completed value, then close as many parents as possible.
        auto chars = node.chars;
        for (;;) {
            r.space();
            if (parents_.empty()) {
                if (r.i != text.size()) return reject(JsonError::trailing_data);
                return JsonValue(text, nodes_.data());
            }
            const auto parent = parents_.back();
            auto& container = nodes_[parent];
            container.chars += chars;
            if (r.take(',')) {
                r.space();
                break;
            }
            if (!r.take(container.kind == Kind::object ? '}' : ']'))
                return reject(JsonError::expected_separator);
            container.end = r.i;
            container.width = nodes_.size() - parent;
            chars = container.chars;
            parents_.pop_back();
        }
    }
}

} // namespace train_jsonl
