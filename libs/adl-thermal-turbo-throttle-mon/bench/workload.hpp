// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace workload {

// Unsigned x signed byte dot product, accumulated modulo 2^32.
using Dot = std::uint32_t (*)(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;

struct Kernel {
    const char* name;
    Dot run;
};

// Always includes the portable reference, fastest supported ISA last.
std::span<const Kernel> available() noexcept;
std::uint32_t scalar(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;
std::uint32_t avx2(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;
std::uint32_t vnni(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;

} // namespace workload
