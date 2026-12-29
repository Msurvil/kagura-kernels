// SPDX-License-Identifier: MIT
#pragma once

#include "avx_q8k_gemv.h"

namespace q8k::detail {

struct Kernels {
    void (*quantize)(const float*, BlockQ8K*, std::size_t) noexcept;
    std::int32_t (*integer)(const BlockQ8K&, const BlockQ8K&) noexcept;
    float (*dot)(const BlockQ8K*, const BlockQ8K*, std::size_t) noexcept;
    void (*gemm)(MatrixViewQ8K, MatrixViewQ8K, float*, std::size_t) noexcept;
};

extern const Kernels scalar;
#if Q8K_AVX2
extern const Kernels avx2;
void quantize_avx2(const float*, BlockQ8K*, std::size_t) noexcept;
#endif
#if Q8K_VNNI
extern const Kernels vnni;
#endif

} // namespace q8k::detail
