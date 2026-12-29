// SPDX-License-Identifier: MIT
#include "runtime.hpp"

#include <charconv>
#include <cmath>

namespace chat_template::detail {

double finite_number(double number, Location at) {
    if (!std::isfinite(number)) fail(ErrorCode::value_error, at, "non-finite number");
    return number;
}

unsigned decode(std::string_view s, std::size_t& offset, Location at) {
    const auto lead = static_cast<unsigned char>(s[offset++]);
    if (lead < 0x80) return lead;
    const unsigned count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    if (lead < 0xc2 || lead > 0xf4 || count > s.size() - offset)
        fail(ErrorCode::value_error, at, "invalid UTF-8");
    unsigned n = lead & (0x3fU >> count);
    for (unsigned i = 0; i < count; ++i) {
        const auto next = static_cast<unsigned char>(s[offset++]);
        if ((next & 0xc0) != 0x80) fail(ErrorCode::value_error, at, "invalid UTF-8");
        n = (n << 6) | (next & 63U);
    }
    if ((count == 2 && n < 0x800) || (count == 3 && n < 0x10000) ||
        (n >= 0xd800 && n <= 0xdfff) || n > 0x10ffff)
        fail(ErrorCode::value_error, at, "invalid UTF-8 scalar");
    return n;
}

std::size_t codepoints(std::string_view s, Location at) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < s.size(); ++count) decode(s, i, at);
    return count;
}

namespace {

struct Writer {
    std::string& dest;
    bool json;
    bool output;
    Budget& budget;
    Location at;

    void put(std::string_view text) const { budget.append(dest, text, at, output); }

    void escape(unsigned n) const {
        constexpr char hex[] = "0123456789abcdef";
        const char buf[] = {'\\', 'u', hex[n >> 12], hex[(n >> 8) & 15],
                            hex[(n >> 4) & 15], hex[n & 15]};
        put({buf, sizeof buf});
    }

    void quoted(std::string_view s) const {
        budget.spend(s.size(), at);
        const auto quote = json ? "\"" : "'";
        put(quote);
        std::size_t start = 0;
        for (std::size_t i = 0; i < s.size();) {
            const auto prev = i;
            const auto c = decode(s, i, at);
            const bool html = c == '<' || c == '>' || c == '&' || c == '\'';
            const bool special = json ? (c >= 127 || c == '"' || html) : (c == 127 || c == '\'');
            if (c >= 32 && c != '\\' && !special) continue;
            put(s.substr(start, prev - start));
            start = i;
            switch (c) {
            case '"': put("\\\""); break;
            case '\\': put("\\\\"); break;
            case '\n': put("\\n"); break;
            case '\r': put("\\r"); break;
            case '\t': put("\\t"); break;
            case '\b': put("\\b"); break;
            case '\f': put("\\f"); break;
            default:
                if (!json && c == '\'') put("\\'");
                else if (c <= 0xffff) escape(c);
                else {
                    escape(0xd800 + ((c - 0x10000) >> 10));
                    escape(0xdc00 + (c & 1023));
                }
            }
        }
        put(s.substr(start));
        put(quote);
    }

    void write(const Value& value, std::size_t depth, bool nested = false) const {
        budget.depth(depth, at);
        budget.spend(1, at);
        char buf[64];
        if (const auto* s = value.get_if<std::string>()) {
            if (nested || json) quoted(*s);
            else put(*s);
        } else if (const auto* i = value.get_if<Integer>()) {
            auto result = std::to_chars(buf, buf + sizeof buf, *i);
            put({buf, static_cast<std::size_t>(result.ptr - buf)});
        } else if (const auto* d = value.get_if<double>()) {
            auto result = std::to_chars(buf, buf + sizeof buf, finite_number(*d, at),
                                        std::chars_format::general);
            const std::string_view svalue(buf, static_cast<std::size_t>(result.ptr - buf));
            put(svalue);
            if (svalue.find_first_of(".eE") == std::string_view::npos) put(".0");
        } else if (const auto* b = value.get_if<bool>()) {
            put(json ? (*b ? "true" : "false") : (*b ? "True" : "False"));
        } else if (value.get_if<std::monostate>()) {
            put(json ? "null" : "None");
        } else if (const auto* array = value.get_if<Array>()) {
            put("[");
            bool first = true;
            for (const auto& child : *array) {
                if (!first) put(", ");
                first = false;
                write(child, depth + 1, true);
            }
            put("]");
        } else if (const auto* object = value.get_if<Object>()) {
            put("{");
            bool first = true;
            for (const auto& [key, child] : *object) {
                if (!first) put(", ");
                first = false;
                quoted(key);
                put(": ");
                write(child, depth + 1, true);
            }
            put("}");
        } else if (value.get_if<Undefined>() && !json) {
            if (nested) put("Undefined");
        } else {
            fail(ErrorCode::type_error, at, "cannot serialize this value");
        }
    }
};

} // namespace

void format(std::string& dest, const Value& value, bool json, bool output,
            Budget& budget, Location at, std::size_t depth) {
    Writer{dest, json, output, budget, at}.write(value, depth);
}

} // namespace chat_template::detail
