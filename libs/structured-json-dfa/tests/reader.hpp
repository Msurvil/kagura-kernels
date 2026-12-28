// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <string_view>

// Independent, whole-document syntax checker for generated test instances.
// Uses lookahead and recursive descent, without any library decoder code.
class Reader {
    std::string_view input;
    std::size_t pos = 0;

    char peek() const { return pos < input.size() ? input[pos] : '\0'; }

    bool take(char c) {
        if (peek() != c) return false;
        ++pos;
        return true;
    }

    void space() {
        while (take(' ') || take('\n') || take('\t') || take('\r')) {}
    }

    int unit() {
        int code = 0;
        for (int i = 0; i < 4; ++i) {
            char c = peek();
            if (c >= 'A' && c <= 'F') c = static_cast<char>(c + 'a' - 'A');
            const auto digit = std::string_view("0123456789abcdef").find(c);
            if (digit == std::string_view::npos) return -1;
            code = 16 * code + static_cast<int>(digit);
            ++pos;
        }
        return code;
    }

    bool quoted() {
        if (!take('"')) return false;
        while (!take('"')) {
            if (take('\\')) {
                if (take('u')) {
                    const int first = unit();
                    if (first < 0 || (first >= 0xdc00 && first <= 0xdfff)) return false;
                    if (first >= 0xd800 && first < 0xdc00) {
                        if (!take('\\') || !take('u')) return false;
                        const int second = unit();
                        if (second < 0xdc00 || second > 0xdfff) return false;
                    }
                } else {
                    if (std::string_view("\"\\/bfnrt").find(peek()) == std::string_view::npos)
                        return false;
                    ++pos;
                }
                continue;
            }
            const auto lead = static_cast<unsigned char>(peek());
            if (lead < 0x20) return false;
            ++pos;
            if (lead <= 0x7f) continue;
            if (lead < 0xc2 || lead > 0xf4) return false;
            const int extra = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
            const auto next = static_cast<unsigned char>(peek());
            if ((lead == 0xe0 && next < 0xa0) || (lead == 0xed && next > 0x9f) ||
                (lead == 0xf0 && next < 0x90) || (lead == 0xf4 && next > 0x8f)) return false;
            for (int i = 0; i < extra; ++i) {
                if ((static_cast<unsigned char>(peek()) & 0xc0) != 0x80) return false;
                ++pos;
            }
        }
        return true;
    }

    bool digits() {
        const auto start = pos;
        while (peek() >= '0' && peek() <= '9') ++pos;
        return start != pos;
    }

    bool value() {
        space();
        if (peek() == '"') return quoted();
        if (peek() == '[' || peek() == '{') {
            const bool object = peek() == '{';
            const char close = object ? '}' : ']';
            ++pos;
            space();
            if (take(close)) return true;
            do {
                if (object) {
                    space();
                    if (!quoted()) return false;
                    space();
                    if (!take(':')) return false;
                }
                if (!value()) return false;
                space();
            } while (take(','));
            return take(close);
        }
        for (std::string_view literal : {"true", "false", "null"}) {
            if (input.substr(pos).starts_with(literal)) {
                pos += literal.size();
                return true;
            }
        }
        take('-');
        if (!take('0') && !digits()) return false;
        if (take('.') && !digits()) return false;
        if (take('E') || take('e')) {
            if (!take('-')) take('+');
            if (!digits()) return false;
        }
        return true;
    }

public:
    explicit Reader(std::string_view document) : input(document) {}
    bool valid() {
        if (!value()) return false;
        space();
        return pos == input.size();
    }
};
