// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

namespace chat_template::detail {

enum class SegmentKind { text, output, statement, end };
struct Segment {
    SegmentKind kind;
    Location at;
    std::string_view text;
};

enum class TokenKind { name, number, string, symbol, end };
struct Token {
    TokenKind kind;
    Location at;
    std::string_view text;
};

class Lexer {
    std::string_view source_;
    std::size_t offset_ = 0;
    Location at_;
    std::string_view close_;
    std::size_t brackets_ = 0;

    char peek(std::size_t ahead = 0) const {
        return offset_ + ahead < source_.size() ? source_[offset_ + ahead] : '\0';
    }
    bool starts(std::string_view s) const { return source_.substr(offset_).starts_with(s); }
    char advance() {
        const char c = source_[offset_++];
        if (c == '\n') {
            ++at_.line;
            at_.column = 1;
        } else {
            ++at_.column;
        }
        return c;
    }
    void whitespace() {
        while (space(peek())) advance();
    }
    bool finish_tag() {
        const bool trim = peek() == '-' && source_.substr(offset_ + 1).starts_with(close_);
        if (!trim && !starts(close_)) return false;
        if (trim) advance();
        advance();
        advance();
        if (trim) whitespace();
        return true;
    }
    bool marker() const {
        return peek() == '{' && (peek(1) == '{' || peek(1) == '%' || peek(1) == '#');
    }
    static bool digit(char c) { return '0' <= c && c <= '9'; }
    static bool letter(char c) {
        return c == '_' || ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z');
    }

public:
    explicit Lexer(std::string_view source) : source_(source) {}

    Segment segment() {
        while (offset_ < source_.size()) {
            const auto start = offset_;
            const auto pos = at_;
            if (!marker()) {
                while (offset_ < source_.size() && !marker()) advance();
                auto end = offset_;
                if (peek(2) == '-')
                    while (end > start && space(source_[end - 1])) --end;
                if (end != start) return {SegmentKind::text, pos, source_.substr(start, end - start)};
                continue;
            }
            advance();
            const char kind = advance();
            if (peek() == '-') advance();
            if (kind == '#') {
                close_ = "#}";
                while (!finish_tag()) {
                    if (offset_ == source_.size())
                        fail(ErrorCode::syntax_error, pos, "unterminated comment");
                    advance();
                }
                continue;
            }
            brackets_ = 0;
            close_ = kind == '{' ? "}}" : "%}";
            return {kind == '{' ? SegmentKind::output : SegmentKind::statement, pos, {}};
        }
        return {SegmentKind::end, at_, {}};
    }

    Token token() {
        whitespace();
        const auto pos = at_;
        const auto start = offset_;
        if (brackets_ == 0 && finish_tag()) return {TokenKind::end, pos, {}};
        if (offset_ == source_.size()) fail(ErrorCode::syntax_error, pos, "unterminated tag");
        const char c = advance();
        TokenKind kind = TokenKind::symbol;
        if (letter(c)) {
            while (letter(peek()) || digit(peek())) advance();
            kind = TokenKind::name;
        } else if (digit(c) || (c == '.' && digit(peek()))) {
            while (digit(peek())) advance();
            if (c != '.' && peek() == '.' && digit(peek(1))) {
                advance();
                while (digit(peek())) advance();
            }
            if (peek() == 'e' || peek() == 'E') {
                advance();
                if (peek() == '+' || peek() == '-') advance();
                if (!digit(peek())) fail(ErrorCode::syntax_error, at_, "expected exponent digits");
                while (digit(peek())) advance();
            }
            kind = TokenKind::number;
        } else if (c == '\'' || c == '"') {
            for (;;) {
                if (offset_ == source_.size()) fail(ErrorCode::syntax_error, pos, "unterminated string");
                const char ch = advance();
                if (ch == c) break;
                if (ch == '\\' && offset_ != source_.size()) advance();
            }
            kind = TokenKind::string;
        } else if (c == '(' || c == '[' || c == '{') {
            ++brackets_;
        } else if (c == ')' || c == ']' || c == '}') {
            if (brackets_ == 0) fail(ErrorCode::syntax_error, pos, "unexpected closing bracket");
            --brackets_;
        } else if ((c == '!' || c == '=' || c == '<' || c == '>') && peek() == '=') {
            advance();
        } else if (std::string_view(".,:|+=~<>-").find(c) == std::string_view::npos) {
            fail(ErrorCode::syntax_error, pos, "unexpected character");
        }
        return {kind, pos, source_.substr(start, offset_ - start)};
    }
};

} // namespace chat_template::detail
