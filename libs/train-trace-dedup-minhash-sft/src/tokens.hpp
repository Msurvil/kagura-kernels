#pragma once

#include "trace_dedup/content.hpp"

#include <bit>
#include <cstddef>

namespace trace_dedup::detail {

constexpr unsigned char byte(char c) noexcept {
    return std::bit_cast<unsigned char>(c);
}

constexpr std::uint64_t mix(std::uint64_t value) noexcept {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

class Tokens {
    std::string_view rest_;
    Comments comments_;

    static bool word(char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
               (c >= 'A' && c <= 'Z') || c == '_' || byte(c) >= 128;
    }

    std::size_t literal_length(char quote) const noexcept {
        const bool triple = rest_.size() >= 3 && rest_[1] == quote && rest_[2] == quote;
        const auto delimiter = rest_.substr(0, triple ? 3 : 1);
        std::size_t i = delimiter.size();
        while (i < rest_.size()) {
            if (rest_[i] == '\\') {
                ++i;
                if (i < rest_.size()) ++i;
            } else if (rest_.substr(i).starts_with(delimiter)) {
                return i + delimiter.size();
            } else {
                ++i;
            }
        }
        return rest_.size();
    }

    std::size_t token_length() const noexcept {
        const char c = rest_.front();
        if (word(c)) {
            std::size_t i = 1;
            while (i < rest_.size() && word(rest_[i])) ++i;
            return i;
        }
        if (c == '"' || c == '\'' || c == '`') return literal_length(c);
        if (c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}' ||
            c == ',' || c == ';') return 1;
        // Preserve the difference between adjacent operators and separated symbols.
        static constexpr std::string_view operators[] = {
            "<<=", ">>=", "...", "==", "!=", ">=", "<=", "=>", "->", "::", "++", "--",
            "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "&&", "||", "<<", ">>",
            "**", "//", ":="};
        for (auto op : operators) {
            if (rest_.starts_with(op)) return op.size();
        }
        return 1;
    }

public:
    explicit Tokens(std::string_view input, Comments comments = Comments::none) noexcept
        : rest_(input), comments_(comments) {}

    std::string_view next() noexcept {
        const bool slash = comments_ == Comments::mixed || comments_ == Comments::slash;
        const bool hash = comments_ == Comments::mixed || comments_ == Comments::hash;
        while (!rest_.empty()) {
            const char c = rest_.front();
            if (c == ' ' || (c >= '\t' && c <= '\r')) {
                rest_.remove_prefix(1);
            } else if ((hash && c == '#') || (slash && rest_.starts_with("//"))) {
                const auto end = rest_.find_first_of("\r\n");
                if (end == rest_.npos) return {};
                rest_.remove_prefix(end);
            } else if (slash && rest_.starts_with("/*")) {
                const auto end = rest_.find("*/", 2);
                if (end == rest_.npos) return {};
                rest_.remove_prefix(end + 2);
            } else {
                auto token = rest_.substr(0, token_length());
                rest_.remove_prefix(token.size());
                return token;
            }
        }
        return {};
    }
};

} // namespace trace_dedup::detail
