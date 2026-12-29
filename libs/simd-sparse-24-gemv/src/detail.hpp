// SPDX-License-Identifier: MIT
#pragma once

#include "sparse24.hpp"

namespace sparse24::detail {

using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;

inline constexpr size_t tile = 8;

inline uint8_t nibble(const uint8_t* metadata, size_t group) noexcept {
    return (metadata[group / 2] >> (4 * (group % 2))) & 15;
}

inline bool valid_pair(uint8_t byte) noexcept {
    return (byte & 3) < ((byte >> 2) & 3) && ((byte >> 4) & 3) < (byte >> 6);
}

// The scalar routines also handle the final block of fewer than eight rows.
template<class T>
void compress_scalar(Shape, const T*, T*, uint8_t*) noexcept;
template<class T>
void decompress_scalar(Shape, const T*, const uint8_t*, T*) noexcept;
void gemv_scalar(Shape, size_t m, const float*, const uint8_t*, const float*, float*,
                 size_t first_row = 0) noexcept;

#ifdef SPARSE24_WITH_AVX2
bool valid_pairs_avx2(const uint8_t*, size_t bytes) noexcept;
template<class T>
void compress_avx2(Shape, const T*, T*, uint8_t*) noexcept;
template<class T>
void decompress_avx2(Shape, const T*, const uint8_t*, T*) noexcept;
void gemv_avx2(Shape, size_t m, const float*, const uint8_t*, const float*, float*) noexcept;
#endif

} // namespace sparse24::detail
