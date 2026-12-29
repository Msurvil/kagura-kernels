// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq3s::detail {
void avx2(MatrixView w, const BlockQ8K* x, std::size_t m, float* y) noexcept {
    dispatch_batch(w, x, m, y);
}
} // namespace iq3s::detail
