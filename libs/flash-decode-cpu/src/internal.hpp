// SPDX-License-Identifier: MIT
#pragma once

#include "flash_decode.hpp"

namespace fdc::detail {

inline constexpr std::size_t max_dim = 256;

// Empty statistics spans select direct output without split metadata.
void scalar(const Params&, std::size_t begin, std::size_t end, Split) noexcept;
#ifdef FDC_HAVE_AVX2
void avx2(const Params&, std::size_t begin, std::size_t end, Split) noexcept;
#endif

}  // namespace fdc::detail
