#pragma once

#include <string_view>

namespace serve::detail {

constexpr bool digit(char c) noexcept { return c >= '0' && c <= '9'; }
constexpr char lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}
constexpr bool alpha(char c) noexcept { return lower(c) >= 'a' && lower(c) <= 'z'; }
constexpr bool hex(char c) noexcept { return digit(c) || (lower(c) >= 'a' && lower(c) <= 'f'); }
constexpr bool token_char(char c) noexcept {
    return alpha(c) || digit(c) || std::string_view("!#$%&'*+-.^_`|~").find(c) != std::string_view::npos;
}
constexpr bool value_char(char c) noexcept {
    return c == '\t' || (static_cast<unsigned char>(c) >= 32 && c != 127);
}
constexpr bool iequal(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (lower(a[i]) != lower(b[i])) return false;
    return true;
}
constexpr bool whitespace(char c) noexcept { return c == ' ' || c == '\t'; }
constexpr std::string_view trim(std::string_view s) noexcept {
    while (!s.empty() && whitespace(s.front())) s.remove_prefix(1);
    while (!s.empty() && whitespace(s.back())) s.remove_suffix(1);
    return s;
}

} // namespace serve::detail
