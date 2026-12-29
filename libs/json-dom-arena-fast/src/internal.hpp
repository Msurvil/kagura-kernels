// SPDX-License-Identifier: MIT
#pragma once

#include "json_dom_arena_fast/json.hpp"

#if !defined(JSON_ARENA_NO_AVX2) && !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)) && \
    (defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__))
#define JSON_ARENA_X86 1
#endif

namespace json_arena::detail {

constexpr std::uint32_t low(std::uint64_t bits) noexcept {
    return static_cast<std::uint32_t>(bits);
}
constexpr std::uint32_t high(std::uint64_t bits) noexcept {
    return static_cast<std::uint32_t>(bits >> 32);
}
// For strings, (offset, length). For containers, (child count, parent index).
constexpr std::uint64_t pack(std::uint32_t lo, std::uint32_t hi) noexcept {
    return lo | (std::uint64_t{hi} << 32);
}

#ifdef JSON_ARENA_X86
struct Block {
    std::uint32_t spaces;
    std::uint32_t punctuation; // six structural characters and quotes
    std::uint32_t special;     // quotes, backslashes, controls, non-ASCII
};
Block scan32(const char* data) noexcept;
#endif

} // namespace json_arena::detail
