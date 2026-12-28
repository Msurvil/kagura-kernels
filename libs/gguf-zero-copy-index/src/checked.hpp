// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <limits>

namespace gguf::detail {

using u64 = std::uint64_t;
constexpr auto max_u64 = (std::numeric_limits<u64>::max)();

constexpr bool add(u64 a, u64 b, u64& result) noexcept {
    if (b > max_u64 - a) return false;
    result = a + b;
    return true;
}

constexpr bool multiply(u64 a, u64 b, u64& result) noexcept {
    if (a != 0 && b > max_u64 / a) return false;
    result = a * b;
    return true;
}

// alignment is a validated power of two.
constexpr bool round_up(u64 value, u64 alignment, u64& result) noexcept {
    const auto mask = alignment - 1;
    if (!add(value, mask, result)) return false;
    result &= ~mask;
    return true;
}

} // namespace gguf::detail
