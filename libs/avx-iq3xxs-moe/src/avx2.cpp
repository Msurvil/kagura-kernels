// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq3xxs::detail {
void avx2(MatrixView w, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    run_batch(w, m, x, y);
}
} // namespace iq3xxs::detail
