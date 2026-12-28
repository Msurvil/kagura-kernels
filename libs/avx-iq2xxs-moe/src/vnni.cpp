// SPDX-License-Identifier: MIT
#define IQ2XXS_COMPILE_VNNI
#include "simd.hpp"

namespace iq2xxs::detail {
void vnni_gemv(MatrixView w, const BlockQ8* x, float* y, std::size_t m) noexcept {
    simd_gemv(w, x, y, m);
}
} // namespace iq2xxs::detail
