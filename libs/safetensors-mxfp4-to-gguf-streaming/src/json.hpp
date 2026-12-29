#pragma once

#include "internal.hpp"

#include <charconv>

namespace mxpack::detail {

// Forward-only JSON cursor. Only the current key/value needs decoding.
class Json {
    std::string_view rest_;

    static bool digit(char c) { return c >= '0' && c <= '9'; }
    char peek() const { return rest_.empty() ? '\0' : rest_.front(); }
    unsigned char next() {
        require(!rest_.empty(), "unexpected end of JSON");
        auto c = static_cast<unsigned char>(rest_.front());
        rest_.remove_prefix(1);
        return c;
    }
    bool take(char c) {
        if (peek() != c) return false;
        rest_.remove_prefix(1);
        return true;
    }
    void ws() {
        while (take(' ') || take('\t') || take('\n') || take('\r')) {}
    }
    void expect(char c) { require(take(c), "invalid JSON syntax"); }

    u32 hex4() {
        u32 code = 0;
        for (int i = 0; i < 4; ++i) {
            auto c = next();
            code *= 16;
            if (digit(c)) code += c - '0';
            else if (c >= 'a' && c <= 'f') code += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') code += c - 'A' + 10;
            else throw std::runtime_error("invalid JSON unicode escape");
        }
        return code;
    }
    static void append(std::string& s, u32 code) {
        require(code && code <= 0x10ffff && (code < 0xd800 || code > 0xdfff),
                "invalid unicode scalar or NUL");
        if (code < 128) {
            s += static_cast<char>(code);
            return;
        }
        unsigned trailing = code < 2048 ? 1 : (code < 65536 ? 2 : 3);
        unsigned lead = trailing == 1 ? 0xc0 : (trailing == 2 ? 0xe0 : 0xf0);
        s += static_cast<char>(lead | (code >> (6 * trailing)));
        while (trailing) {
            --trailing;
            s += static_cast<char>(0x80 | ((code >> (6 * trailing)) & 63));
        }
    }
    void escape(std::string& s) {
        char c = static_cast<char>(next());
        switch (c) {
            case '"': case '/': case '\\': s += c; return;
            case 'b': s += '\b'; return;
            case 'f': s += '\f'; return;
            case 'r': s += '\r'; return;
            case 'n': s += '\n'; return;
            case 't': s += '\t'; return;
            case 'u': {
                auto code = hex4();
                if (code >= 0xd800 && code < 0xdc00) {
                    expect('\\');
                    expect('u');
                    auto low = hex4();
                    require(low >= 0xdc00 && low < 0xe000, "invalid surrogate pair");
                    code = 65536 + (code - 0xd800) * 1024 + low - 0xdc00;
                }
                append(s, code);
                return;
            }
            default: throw std::runtime_error("invalid JSON escape");
        }
    }
    void digits() {
        require(digit(peek()), "expected digits");
        while (digit(peek())) next();
    }

public:
    explicit Json(std::string_view input) : rest_(input) {}

    std::string string(std::size_t limit = max_name) {
        ws();
        expect('"');
        std::string s;
        while (!take('"')) {
            auto c = next();
            require(c >= 32, "control character in JSON string");
            if (c == '\\') escape(s);
            else if (c < 128) s += static_cast<char>(c);
            else {
                require(c >= 0xc2 && c < 0xf5, "invalid UTF-8");
                unsigned k = c < 0xe0 ? 1 : (c < 0xf0 ? 2 : 3);
                u32 code = c & (63 >> k);
                for (unsigned j = 0; j < k; ++j) {
                    auto tail = next();
                    require((tail >> 6) == 2, "invalid UTF-8 continuation");
                    code = (code << 6) | (tail & 63);
                }
                require((k != 2 || code >= 2048) && (k != 3 || code >= 65536),
                        "overlong UTF-8");
                append(s, code);
            }
            require(s.size() <= limit, "JSON string too long");
        }
        return s;
    }

    u64 integer() {
        ws();
        if (take('0')) return 0; // A following digit will fail the delimiter check.
        u64 value = 0;
        auto end = rest_.data() + rest_.size();
        auto r = std::from_chars(rest_.data(), end, value);
        require(r.ec == std::errc{}, "invalid or overflowing unsigned integer");
        rest_.remove_prefix(r.ptr - rest_.data());
        return value;
    }

    template<class Fn>
    void object(Fn fn) {
        ws();
        expect('{');
        ws();
        if (take('}')) return;
        do {
            auto key = string();
            ws();
            expect(':');
            fn(key);
            ws();
        } while (take(','));
        expect('}');
    }

    template<class Fn>
    void array(Fn fn) {
        ws();
        expect('[');
        ws();
        if (take(']')) return;
        do {
            fn();
            ws();
        } while (take(','));
        expect(']');
    }

    // Skip arbitrary index metadata, still checking grammar and nesting depth.
    void skip(unsigned depth = 0) {
        require(depth < 32, "JSON nested too deeply");
        ws();
        if (peek() == '{') return object([&](const auto&) { skip(depth + 1); });
        if (peek() == '[') return array([&] { skip(depth + 1); });
        if (peek() == '"') {
            string(1 << 20);
            return;
        }
        for (std::string_view literal : {"true", "false", "null"}) {
            if (rest_.starts_with(literal)) {
                rest_.remove_prefix(literal.size());
                return;
            }
        }
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            digits();
        }
    }

    void finish() {
        ws();
        require(rest_.empty(), "trailing JSON data");
    }
};

} // namespace mxpack::detail
