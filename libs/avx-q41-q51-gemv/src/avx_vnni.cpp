// SPDX-License-Identifier: MIT
#define QGEMV_USE_VNNI
#include "simd.hpp"

namespace qgemv::detail {

const Kernels vnni{Backend::AVX_VNNI, quantize_avx2, multiply<BlockQ4_1>, multiply<BlockQ5_1>};

}  // namespace qgemv::detail
