// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace load {

// The benchmark uses a fixed-size dot product. Even the worst-case sum
// (1024 * 255 * -128) is well inside the range of an int32_t.
inline constexpr std::size_t length = 1024;
using bytes = std::array<std::uint8_t, length>;
using weights = std::array<std::int8_t, length>;
using dot_function = std::int32_t (*)(const bytes&, const weights&) noexcept;

struct kernel {
    const char* name;
    dot_function dot;
};

std::span<const kernel> supported_kernels() noexcept;
std::int32_t scalar(const bytes&, const weights&) noexcept;
std::int32_t avx2(const bytes&, const weights&) noexcept;
std::int32_t vnni(const bytes&, const weights&) noexcept;

} // namespace load
