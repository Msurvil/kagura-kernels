// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace http_router::detail {

using View = std::string_view;

inline constexpr std::array<View, 9> methods{
    "GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH"};

constexpr std::size_t method_index(View method) noexcept {
    for (std::size_t i = 0; i < methods.size(); ++i) {
        if (methods[i] == method) return i;
    }
    return methods.size();
}

constexpr char lower(char c) noexcept {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
}

constexpr bool equal_ci(View a, View b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (lower(a[i]) != lower(b[i])) return false;
    }
    return true;
}

constexpr bool digit(char c) noexcept { return c >= '0' && c <= '9'; }

constexpr bool alpha(char c) noexcept { return lower(c) >= 'a' && lower(c) <= 'z'; }

constexpr int hex(char c) noexcept {
    if (digit(c)) return c - '0';
    if (lower(c) >= 'a' && lower(c) <= 'f') return lower(c) - 'a' + 10;
    return -1;
}

constexpr bool token_char(char c) noexcept {
    return alpha(c) || digit(c) || View("!#$%&'*+-.^_`|~").find(c) != View::npos;
}

constexpr bool token(View s) noexcept {
    if (s.empty()) return false;
    for (char c : s) {
        if (!token_char(c)) return false;
    }
    return true;
}

constexpr bool ows(char c) noexcept { return c == ' ' || c == '\t'; }

constexpr void skip_ows(View& s) noexcept {
    while (!s.empty() && ows(s.front())) s.remove_prefix(1);
}

constexpr View trim(View s) noexcept {
    skip_ows(s);
    while (!s.empty() && ows(s.back())) s.remove_suffix(1);
    return s;
}

// Consume one delimited item. List callers check for a trailing delimiter separately.
constexpr View take(View& s, char delimiter) noexcept {
    const auto n = s.find(delimiter);
    const auto item = s.substr(0, n);
    s.remove_prefix(n == View::npos ? s.size() : n + 1);
    return item;
}

// RFC 3986 unreserved / pct-encoded / sub-delims plus component-specific characters.
constexpr bool uri_chars(View s, View extra) noexcept {
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (alpha(c) || digit(c) || View("-._~!$&'()*+,;=").find(c) != View::npos ||
            extra.find(c) != View::npos) continue;
        if (c != '%' || s.size() - i < 3 || hex(s[i + 1]) < 0 || hex(s[i + 2]) < 0)
            return false;
        i += 2;
    }
    return true;
}

constexpr bool ipv4(View s) noexcept {
    for (int i = 0; i < 4; ++i) {
        if ((s.find('.') == View::npos) != (i == 3)) return false;
        const auto part = take(s, '.');
        if (part.empty() || part.size() > 3 || (part.size() > 1 && part.front() == '0'))
            return false;
        int number = 0;
        for (char c : part) {
            if (!digit(c)) return false;
            number = 10 * number + (c - '0');
        }
        if (number > 255) return false;
    }
    return true;
}

constexpr bool ip_literal(View s) noexcept {
    if (s.empty()) return false;
    if (lower(s.front()) == 'v') { // IPvFuture
        s.remove_prefix(1);
        const auto version = take(s, '.');
        for (char c : version) {
            if (hex(c) < 0) return false;
        }
        return !version.empty() && !s.empty() && s.find('%') == View::npos && uri_chars(s, ":");
    }
    bool compressed = s.starts_with("::");
    if (compressed) s.remove_prefix(2);
    int groups = 0;
    while (!s.empty()) {
        const bool last = s.find(':') == View::npos;
        const auto part = take(s, ':');
        if (part.empty()) return false;
        if (last && part.find('.') != View::npos) {
            if (!ipv4(part)) return false;
            groups += 2;
            break;
        }
        if (part.size() > 4) return false;
        for (char c : part) {
            if (hex(c) < 0) return false;
        }
        ++groups;
        if (!last && s.empty()) return false;
        if (s.starts_with(':')) {
            if (compressed) return false;
            compressed = true;
            s.remove_prefix(1);
        }
    }
    return compressed ? groups < 8 : groups == 8;
}

constexpr bool authority(View s, bool require_port = false) noexcept {
    if (s.starts_with('[')) {
        const auto end = s.find(']');
        if (end == View::npos || !ip_literal(s.substr(1, end - 1))) return false;
        s.remove_prefix(end + 1);
    } else {
        const auto name = s.substr(0, s.find(':'));
        if (name.empty() || name.find(',') != View::npos || !uri_chars(name, {})) return false;
        s.remove_prefix(name.size());
    }
    if (s.empty()) return !require_port;
    if (!s.starts_with(':') || s.size() == 1) return false;
    s.remove_prefix(1);
    unsigned port = 0;
    for (char c : s) {
        if (!digit(c)) return false;
        port = port * 10 + static_cast<unsigned>(c - '0');
        if (port > 65535) return false;
    }
    return true;
}

// chunk-ext = *( BWS ";" BWS token [ BWS "=" BWS (token / quoted-string) ] )
constexpr bool chunk_extensions(View s) noexcept {
    auto read_token = [&s] {
        const auto before = s.size();
        while (!s.empty() && token_char(s.front())) s.remove_prefix(1);
        return before != s.size();
    };
    while (!s.empty()) {
        skip_ows(s);
        if (!s.starts_with(';')) return false;
        s.remove_prefix(1);
        skip_ows(s);
        if (!read_token()) return false;
        const auto after_name = s;
        skip_ows(s);
        if (!s.starts_with('=')) {
            s = after_name;
            continue;
        }
        s.remove_prefix(1);
        skip_ows(s);
        if (!s.starts_with('"')) {
            if (!read_token()) return false;
            continue;
        }
        s.remove_prefix(1);
        while (!s.empty() && s.front() != '"') {
            if (s.front() == '\\') {
                s.remove_prefix(1);
                if (s.empty()) return false;
            }
            s.remove_prefix(1);
        }
        if (s.empty()) return false;
        s.remove_prefix(1);
    }
    return true;
}

} // namespace http_router::detail
