// SPDX-License-Identifier: MIT
#pragma once
#include <avxq/gemv.hpp>

namespace avxq::detail {

using std::size_t;

// Kept internal so the public header needs no target-specific intrinsics.
std::uint16_t to_half(float f) noexcept;
float from_half(std::uint16_t h) noexcept;

template<class W>
struct Problem {
    const W* w;
    const BlockQ8_0* x;
    float* y;
    size_t rows;
    size_t blocks_per_row;
    size_t batch;
};

void scalar(Problem<BlockQ4_0> p) noexcept;
void scalar(Problem<BlockQ5_0> p) noexcept;
void avx2(Problem<BlockQ4_0> p) noexcept;
void avx2(Problem<BlockQ5_0> p) noexcept;
void avx_vnni(Problem<BlockQ4_0> p) noexcept;
void avx_vnni(Problem<BlockQ5_0> p) noexcept;

BlockQ4_0 pack4(const float* x) noexcept;
BlockQ5_0 pack5(const float* x) noexcept;
void pack8(const float* x, BlockQ8_0* dst, size_t count) noexcept;
BlockQ4_0 pack4_avx2(const float* x) noexcept;
BlockQ5_0 pack5_avx2(const float* x) noexcept;
void pack8_avx2(const float* x, BlockQ8_0* dst, size_t count) noexcept;

} // namespace avxq::detail
