// SPDX-License-Identifier: MIT
#pragma once

#include "simd_hadamard_walsh.hpp"

namespace shw::detail {

using Kernel = void(const float*, float*, const std::uint8_t*, std::size_t, std::size_t, bool) noexcept;
Kernel scalar_rows;
#ifdef SHW_HAS_AVX2
Kernel avx2_rows;
#endif

Kernel* resolve(Backend backend) noexcept;
Status validate(const void* input, void* output, std::size_t element_size, std::size_t rows,
                std::size_t n, const Signs* signs) noexcept;

} // namespace shw::detail
