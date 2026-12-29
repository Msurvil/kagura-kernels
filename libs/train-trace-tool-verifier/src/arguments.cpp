#include "arguments.hpp"

#include <charconv>
#include <system_error>

namespace train_trace::detail {
namespace {

using View = std::string_view;

bool digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

struct Cursor {
    View input;
    std::size_t pos = 0;

    char peek() const noexcept {
        return pos < input.size() ? input[pos] : '\0';
    }

    bool take(char c) noexcept {
        if (peek() != c) return false;
        ++pos;
        return true;
    }

    void space() noexcept {
        while (take(' ') || take('\t') || take('\n') || take('\r')) {}
    }

    bool hex_quad(std::uint32_t& out) noexcept {
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = peek();
            out *= 16;
            if (digit(c)) out += c - '0';
            else if (c >= 'a' && c <= 'f') out += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') out += c - 'A' + 10;
            else return false;
            ++pos;
        }
        return true;
    }

    bool escape(std::uint32_t& cp) noexcept {
        if (pos == input.size()) return false;
        const char c = input[pos++];
        switch (c) {
        case '"': case '/': case '\\': cp = c; return true;
        case 'b': cp = '\b'; return true;
        case 'f': cp = '\f'; return true;
        case 'n': cp = '\n'; return true;
        case 'r': cp = '\r'; return true;
        case 't': cp = '\t'; return true;
        case 'u': break;
        default: return false;
        }
        if (!hex_quad(cp)) return false;
        if (cp < 0xd800 || cp > 0xdfff) return true;
        if (cp >= 0xdc00 || !take('\\') || !take('u')) return false;
        std::uint32_t low;
        if (!hex_quad(low) || low < 0xdc00 || low > 0xdfff) return false;
        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
        return true;
    }

    // Read one Unicode scalar. Schema names are already decoded UTF-8.
    bool scalar(std::uint32_t& cp, bool json) noexcept {
        if (pos == input.size()) return false;
        cp = static_cast<unsigned char>(input[pos++]);
        if (json && cp == '\\') return escape(cp);
        if (cp < 0x80) return !json || cp >= 0x20;
        if (cp < 0xc2 || cp > 0xf4) return false;
        const int count = cp < 0xe0 ? 1 : cp < 0xf0 ? 2 : 3;
        cp &= 0x7fu >> (count + 1);
        for (int i = 0; i < count; ++i) {
            const auto next = static_cast<unsigned char>(peek());
            if ((next & 0xc0) != 0x80) return false;
            ++pos;
            cp = (cp << 6) | (next & 0x3f);
        }
        return (count < 2 || cp >= 0x800) && (count < 3 || cp >= 0x10000)
            && (cp < 0xd800 || cp > 0xdfff) && cp <= 0x10ffff;
    }
};

bool same_key(View a, View b, bool b_is_json) noexcept {
    if (a.find('\\') == View::npos && (!b_is_json || b.find('\\') == View::npos))
        return a == b;
    Cursor left{a}, right{b};
    while (left.pos < a.size()) {
        std::uint32_t x, y;
        if (!left.scalar(x, true) || !right.scalar(y, b_is_json) || x != y) return false;
    }
    return right.pos == b.size();
}

enum class Kind { string, integer, boolean, array, object, other };

bool matches(Kind kind, Type type) noexcept {
    switch (type) {
    case Type::string: return kind == Kind::string;
    case Type::integer: return kind == Kind::integer;
    case Type::boolean: return kind == Kind::boolean;
    case Type::array: return kind == Kind::array;
    case Type::object: return kind == Kind::object;
    }
    return false;
}

class Parser : private Cursor {
public:
    Parser(View text, const ToolSchema* schema) noexcept : Cursor{text}, schema_(schema) {}

    ArgumentCheck run() noexcept {
        space();
        const auto start = pos;
        Kind root{};
        if (!value(0, root))
            return {too_deep_ ? Code::JSON_DEPTH_LIMIT : Code::INVALID_JSON_ARGS, pos};
        space();
        if (pos != input.size()) return {Code::INVALID_JSON_ARGS, pos};
        if (root != Kind::object) return {Code::SCHEMA_MISMATCH, start};
        if (mismatch_ != no_position) return {Code::SCHEMA_MISMATCH, mismatch_};
        return {};
    }

private:
    const ToolSchema* schema_;
    std::size_t mismatch_ = no_position;
    bool too_deep_ = false;

    void mismatch(std::size_t at) noexcept {
        if (mismatch_ == no_position) mismatch_ = at;
    }

    bool string() noexcept {
        if (!take('"')) return false;
        while (!take('"')) {
            std::uint32_t cp;
            if (!scalar(cp, true)) return false;
        }
        return true;
    }

    bool digits() noexcept {
        if (!digit(peek())) return false;
        do { ++pos; } while (digit(peek()));
        return true;
    }

    bool number(Kind& kind) noexcept {
        const auto begin = pos;
        take('-');
        if (!take('0') && !digits()) return false;
        bool integral = true;
        if (take('.')) {
            if (!digits()) return false;
            integral = false;
        }
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            if (!digits()) return false;
            integral = false;
        }
        if (integral) {
            std::int64_t parsed;
            const auto status = std::from_chars(input.data() + begin, input.data() + pos, parsed);
            if (status.ec == std::errc{}) kind = Kind::integer;
        }
        return true;
    }

    bool literal(View token) noexcept {
        for (char c : token) {
            if (!take(c)) return false;
        }
        return true;
    }

    bool value(std::size_t depth, Kind& kind) noexcept {
        kind = Kind::other;
        if (peek() == '{' || peek() == '[') {
            if (depth == max_json_depth) {
                too_deep_ = true;
                return false;
            }
            if (take('{')) {
                kind = Kind::object;
                return object(depth + 1);
            }
            ++pos;
            kind = Kind::array;
            space();
            if (take(']')) return true;
            do {
                space();
                Kind element;
                if (!value(depth + 1, element)) return false;
                space();
            } while (take(','));
            return take(']');
        }
        switch (peek()) {
        case '"': kind = Kind::string; return string();
        case 't': kind = Kind::boolean; return literal("true");
        case 'f': kind = Kind::boolean; return literal("false");
        case 'n': return literal("null");
        default: return number(kind);
        }
    }

    bool member(std::size_t depth, View& key, Kind& kind) noexcept {
        const auto start = pos;
        if (!string()) return false;
        key = input.substr(start + 1, pos - start - 2);
        space();
        if (!take(':')) return false;
        space();
        return value(depth, kind);
    }

    // Cache typical root objects. For wider objects, re-read validated members
    // instead of imposing a key limit or allocating a set of decoded strings.
    std::array<View, 16> keys_;
    std::size_t key_count_ = 0;

    bool duplicate(View key, std::size_t first, std::size_t current) noexcept {
        if (key_count_ < keys_.size()) {
            for (std::size_t i = 0; i < key_count_; ++i) {
                if (same_key(key, keys_[i], true)) return true;
            }
            keys_[key_count_++] = key;
            return false;
        }
        Parser prior(input, nullptr);
        prior.pos = first;
        while (prior.pos < current) {
            View previous;
            Kind kind;
            if (!prior.member(1, previous, kind) || same_key(key, previous, true)) return true;
            prior.space();
            prior.take(',');
            prior.space();
        }
        return false;
    }

    void check_member(View key, Kind kind, std::size_t start,
                      std::size_t& required_found) noexcept {
        if (!schema_) return;
        for (const auto& field : schema_->fields) {
            if (!same_key(key, field.key, false)) continue;
            if (!matches(kind, field.type)) mismatch(start);
            if (field.required) ++required_found;
            return;
        }
        if (!schema_->allow_extra) mismatch(start);
    }

    bool object(std::size_t depth) noexcept {
        space();
        const auto first = pos;
        std::size_t required_found = 0;
        if (peek() != '}') {
            do {
                space();
                const auto start = pos;
                View key;
                Kind kind;
                if (!member(depth, key, kind)) return false;
                if (depth == 1 && mismatch_ == no_position) {
                    if (duplicate(key, first, start)) mismatch(start);
                    else check_member(key, kind, start, required_found);
                }
                space();
            } while (take(','));
        }
        if (!take('}')) return false;
        if (depth == 1 && schema_) {
            std::size_t required = 0;
            for (const auto& field : schema_->fields) required += field.required;
            if (required_found != required) mismatch(pos - 1);
        }
        return true;
    }
};

} // namespace

ArgumentCheck check_arguments(std::string_view json, const ToolSchema* schema) noexcept {
    return Parser(json, schema).run();
}

} // namespace train_trace::detail
