// SPDX-License-Identifier: MIT
#define Q8K_DPBUSD _mm256_dpbusd_avx_epi32
#include "simd.h"

namespace q8k::detail {
constinit const Kernels vnni{quantize_avx2, integer, dot, gemm};
} // namespace q8k::detail
