// SPDX-License-Identifier: MIT
#define IQ3S_USE_VNNI
#include "simd.hpp"

namespace iq3s::detail {
void vnni(MatrixView w, const BlockQ8K* x, std::size_t m, float* y) noexcept {
    dispatch_batch(w, x, m, y);
}
} // namespace iq3s::detail
