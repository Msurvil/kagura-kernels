// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace vbs::detail {

// Preconditions for internal kernels: 128 integers, 16 * width available bytes,
// width in [0, 32], and no input bits above width when packing.
struct Kernels {
    unsigned (*width)(const std::uint32_t*) noexcept;
    void (*pack)(const std::uint32_t*, std::uint8_t*, unsigned) noexcept;
    void (*unpack)(const std::uint8_t*, std::uint32_t*, unsigned) noexcept;
};

#ifdef VBS_HAVE_AVX2
extern const Kernels avx2;
#endif
const Kernels& auto_kernels() noexcept;

} // namespace vbs::detail
