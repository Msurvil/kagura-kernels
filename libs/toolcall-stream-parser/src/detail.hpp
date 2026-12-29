// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace toolcall::detail {

inline bool space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

// Validate UTF-8 without assuming that a code point fits in the current chunk.
struct Utf8 {
    int remaining = 0;
    unsigned char low = 0x80, high = 0xbf;

    bool accept(char c) {
        const auto b = static_cast<unsigned char>(c);
        if (remaining) {
            if (b < low || b > high) return false;
            --remaining;
            low = 0x80;
            high = 0xbf;
        } else if (b >= 0x80) {
            if (b < 0xc2 || b > 0xf4) return false;
            remaining = b < 0xe0 ? 1 : b < 0xf0 ? 2 : 3;
            if (b == 0xe0) low = 0xa0;
            if (b == 0xed) high = 0x9f;
            if (b == 0xf0) low = 0x90;
            if (b == 0xf4) high = 0x8f;
        }
        return true;
    }
};

void append_utf8(std::string& out, unsigned value);

class JsonCall {
public:
    bool accept(char c, std::size_t offset);
    bool complete() const { return done_; }
    bool in_string() const {
        return token_ != Token::none && token_ != Token::number && token_ != Token::literal;
    }

    std::string name;
    bool name_ready = false;
    std::size_t args_begin = std::string::npos;
    std::size_t args_end = std::string::npos;

private:
    // One frame per open container. The parent is already in its after-value
    // state while parsing a child, so even very deep input needs no recursion.
    enum class Phase { first_key, key, colon, value, object_next, first_item, item, array_next };
    enum class Field { other, name, args };
    enum class Token { none, string, escape, hex, pair_slash, pair_u, literal, number };
    enum class Number { minus, zero, integer, dot, fraction, exp, sign, exponent };

    std::vector<Phase> stack_;
    Field field_ = Field::other;
    Token token_ = Token::none;
    Number number_ = Number::integer;
    bool done_ = false, key_ = false, capture_ = false;
    std::string decoded_;
    std::string_view literal_;
    unsigned hex_left_ = 0, unit_ = 0, surrogate_ = 0;
    Utf8 utf8_;

    bool start_value(char c, std::size_t offset);
    void end_value(std::size_t end);
    void start_string(bool key);
    bool string_byte(char c, std::size_t offset);
    bool number_byte(char c);
};

class XmlCall {
public:
    bool accept(char c);
    bool finish();

    std::string name;
    bool name_ready = false;
    std::string args;

private:
    enum class Place { before_name, name, parameters, value, closed };
    Place place_ = Place::before_name;
    std::string wrapper_, container_, parameter_, tag_, entity_;
    bool in_tag_ = false, in_entity_ = false, had_container_ = false;
    Utf8 utf8_;

    bool tag(std::string_view token);
    bool set_name(std::string_view text);
    bool text(char c);
};

} // namespace toolcall::detail
