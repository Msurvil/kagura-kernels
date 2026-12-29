// SPDX-License-Identifier: MIT
#define MPRAM_VNNI
#include "simd.hpp"

namespace mpram::detail {
const Kernels avx_vnni{Backend::avx_vnni, quantize_avx2, {mx_dot, iq2_dot, iq1_dot}};
} // namespace mpram::detail
