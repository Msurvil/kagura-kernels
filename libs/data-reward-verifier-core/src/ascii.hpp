#pragma once

#include <string_view>

namespace reward_core::detail {
constexpr bool digit(char c) noexcept { return c >= '0' && c <= '9'; }
constexpr bool letter(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
constexpr bool space(char c) noexcept { return c == ' ' || (c >= '\t' && c <= '\r'); }
constexpr void skip_space(std::string_view& s) noexcept {
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
}
constexpr std::string_view trim(std::string_view s) noexcept {
    skip_space(s);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
}
constexpr bool consume(std::string_view& s, std::string_view prefix) noexcept {
    if (!s.starts_with(prefix)) return false;
    s.remove_prefix(prefix.size());
    return true;
}
} // namespace reward_core::detail
