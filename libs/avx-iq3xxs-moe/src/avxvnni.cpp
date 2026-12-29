// SPDX-License-Identifier: MIT
#define IQ3XXS_USE_VNNI
#include "simd.hpp"

namespace iq3xxs::detail {
void avxvnni(MatrixView w, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    run_batch(w, m, x, y);
}
} // namespace iq3xxs::detail
