// SPDX-License-Identifier: MIT
#pragma once

#include "avx_bf16_gemm.hpp"

#include <bit>
#include <limits>

namespace avx_bf16::detail {

using std::size_t;
using bf16 = std::uint16_t;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline float expand(bf16 x) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(x) << 16);
}

struct Problem {
    size_t m, n, k;
    float alpha;
    const bf16* a;
    size_t lda;
    const bf16* b;
    size_t ldb;
    float beta;
    float* c;
    size_t ldc;
    bool trans_a, trans_b;
};

inline constexpr size_t MR = 6, NR = 16;
inline constexpr size_t MC = 144, KC = 288, NC = 256;
inline constexpr size_t alignment = 64;
inline constexpr size_t panel_bytes = (MC + NC) * KC * sizeof(bf16);
static_assert(MC % MR == 0 && NC % (2 * NR) == 0);

void blocked_gemm(const Problem& g, void* aligned_scratch) noexcept;

} // namespace avx_bf16::detail
