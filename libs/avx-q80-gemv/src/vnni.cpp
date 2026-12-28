// SPDX-License-Identifier: MIT
#define Q80_USE_VNNI
#include "simd.hpp"

namespace q80::detail {

constinit const Kernels vnni{quantize_avx2, integer_dot, dot, gemm};

}  // namespace q80::detail
