// SPDX-License-Identifier: MIT
#pragma once

#include <lz4_weight/codec.hpp>

namespace lz4_weight::detail {

// Process whole groups of 32 elements, leaving the tail to the scalar kernel.
void shuffle_avx2(Input src, Bytes dst, std::size_t width, bool inverse) noexcept;

} // namespace lz4_weight::detail
