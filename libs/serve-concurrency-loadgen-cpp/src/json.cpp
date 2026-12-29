#include "json.hpp"

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace loadgen::json {
namespace {

[[noreturn]] void invalid() { throw std::runtime_error("invalid JSON or UTF-8"); }

// Consume one non-ASCII scalar, rejecting overlong encodings and UTF-16 surrogates.
std::size_t utf8_width(std::string_view s) {
    const auto lead = static_cast<unsigned char>(s[0]);
    if (lead < 0xc2 || lead > 0xf4) invalid();
    const std::size_t count = lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4);
    if (s.size() < count) invalid();
    for (std::size_t i = 1; i < count; ++i) {
        if ((s[i] & 0xc0) != 0x80) invalid();
    }
    const auto second = static_cast<unsigned char>(s[1]);
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
        (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) invalid();
    return count;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    const auto tail = [&](unsigned v) { out += static_cast<char>(0x80 | (v & 63)); };
    if (cp < 128) {
        out += static_cast<char>(cp);
    } else if (cp < 2048) {
        out += static_cast<char>(0xc0 | (cp >> 6));
        tail(cp);
    } else {
        if (cp < 65536) {
            out += static_cast<char>(0xe0 | (cp >> 12));
        } else {
            out += static_cast<char>(0xf0 | (cp >> 18));
            tail(cp >> 12);
        }
        tail(cp >> 6);
        tail(cp);
    }
}

class Parser {
    std::string_view s;

    void space() {
        while (!s.empty() && (s[0] == ' ' || s[0] == '\t' || s[0] == '\r' || s[0] == '\n'))
            s.remove_prefix(1);
    }
    bool take(char c) {
        if (!s.starts_with(c)) return false;
        s.remove_prefix(1);
        return true;
    }
    char next() {
        if (s.empty()) invalid();
        const char c = s.front();
        s.remove_prefix(1);
        return c;
    }
    unsigned hex4() {
        unsigned cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = next();
            cp *= 16;
            if (c >= '0' && c <= '9') cp += static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') cp += static_cast<unsigned>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') cp += static_cast<unsigned>(10 + c - 'A');
            else invalid();
        }
        return cp;
    }
    std::string string() {
        if (!take('"')) invalid();
        std::string out;
        while (!take('"')) {
            if (s.empty() || static_cast<unsigned char>(s[0]) < 32) invalid();
            if (static_cast<unsigned char>(s[0]) >= 128) {
                const auto n = utf8_width(s);
                out.append(s.substr(0, n));
                s.remove_prefix(n);
            } else if (!take('\\')) {
                out += next();
            } else {
                const char c = next();
                switch (c) {
                case '"': case '\\': case '/': out += c; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    auto cp = hex4();
                    if (cp >= 0xd800 && cp < 0xdc00) {
                        if (!take('\\') || !take('u')) invalid();
                        const auto low = hex4();
                        if (low < 0xdc00 || low > 0xdfff) invalid();
                        cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) invalid();
                    append_utf8(out, cp);
                    break;
                }
                default: invalid();
                }
            }
        }
        return out;
    }
    void digits() {
        const auto start = s.size();
        while (!s.empty() && s[0] >= '0' && s[0] <= '9') s.remove_prefix(1);
        if (s.size() == start) invalid();
    }
    Value number() {
        const auto begin = s.data();
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            digits();
        }
        double n = 0;
        const auto r = std::from_chars(begin, s.data(), n);
        if (r.ec != std::errc{} || r.ptr != s.data()) invalid();
        return Value{n};
    }
    Value value(int depth) {
        space();
        if (depth > 64 || s.empty()) invalid();
        if (s[0] == '"') return Value{string()};
        if (take('{')) {
            Value::Object fields;
            space();
            if (!take('}')) {
                do {
                    space();
                    auto key = string();
                    space();
                    if (!take(':')) invalid();
                    if (!fields.emplace(std::move(key), value(depth + 1)).second) invalid();
                    space();
                } while (take(','));
                if (!take('}')) invalid();
            }
            return Value{std::move(fields)};
        }
        if (take('[')) {
            Value::Array items;
            space();
            if (!take(']')) {
                do {
                    items.push_back(value(depth + 1));
                    space();
                } while (take(','));
                if (!take(']')) invalid();
            }
            return Value{std::move(items)};
        }
        if (s.starts_with("null")) { s.remove_prefix(4); return Value{nullptr}; }
        if (s.starts_with("true")) { s.remove_prefix(4); return Value{true}; }
        if (s.starts_with("false")) { s.remove_prefix(5); return Value{false}; }
        return number();
    }

public:
    explicit Parser(std::string_view input) : s(input) {}
    Value parse() {
        auto result = value(0);
        space();
        if (!s.empty()) invalid();
        return result;
    }
};

} // namespace

const Value* Value::find(std::string_view key) const {
    const auto& fields = as<Object>();
    auto it = fields.find(key);
    return it == fields.end() ? nullptr : &it->second;
}

const Value& Value::at(std::string_view key) const {
    if (auto field = find(key)) return *field;
    throw std::runtime_error("missing JSON field");
}

Value parse(std::string_view input) { return Parser(input).parse(); }

std::string quote(std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out = "\"";
    while (!text.empty()) {
        const auto c = static_cast<unsigned char>(text.front());
        if (c >= 128) {
            const auto n = utf8_width(text);
            out.append(text.substr(0, n));
            text.remove_prefix(n);
            continue;
        }
        text.remove_prefix(1);
        if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '\\' || c == '"') out += '\\';
            out += static_cast<char>(c);
        }
    }
    out += '"';
    return out;
}

} // namespace loadgen::json
