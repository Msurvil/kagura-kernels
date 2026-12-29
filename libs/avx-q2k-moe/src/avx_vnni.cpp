// SPDX-License-Identifier: MIT
#define Q2K_USE_AVXVNNI
#include "simd.hpp"

namespace q2k::detail {
void avx_vnni(const MatrixView& w, const BlockQ8K* x, std::size_t m, float* y) noexcept {
    simd(w, x, m, y);
}
}  // namespace q2k::detail
