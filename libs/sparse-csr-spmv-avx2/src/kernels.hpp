// SPDX-License-Identifier: MIT
#pragma once

#include "sparse/spmv.hpp"

#include <cmath>

namespace sparse::detail {

inline float combine(float dot, float alpha, float beta, const float* y) noexcept {
    return beta == 0 ? alpha * dot : std::fma(alpha, dot, beta * *y);
}

#ifdef SPARSE_HAS_AVX2
void csr_avx2(const Csr& a, const float* x, float* y, float alpha, float beta) noexcept;
void bsr_avx2(const Bsr4x4& a, std::size_t m, const float* x, float* y,
              float alpha, float beta) noexcept;
#endif

} // namespace sparse::detail
