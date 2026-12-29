// SPDX-License-Identifier: MIT
#pragma once

#include "avx_q41_q51_gemv.hpp"

#include <limits>
#include <type_traits>

namespace qgemv::detail {

inline constexpr std::size_t max_bytes = std::numeric_limits<std::size_t>::max();

inline bool valid_count(std::size_t count) noexcept {
    return count && count % QK == 0 && count <= max_bytes / sizeof(float);
}

template<class Weight>
inline int code(const Weight& w, std::size_t i) noexcept {
    int q = (w.qs[i % 16] >> (i >= 16 ? 4 : 0)) & 15;
    if constexpr (std::is_same_v<Weight, BlockQ5_1>) {
        q |= ((w.qh[i / 8] >> (i % 8)) & 1) << 4;
    }
    return q;
}

using Quantizer = void (*)(const float*, BlockQ8_1*, std::size_t blocks) noexcept;
template<class Weight>
using Kernel = void (*)(const Weight*, const BlockQ8_1*, float*, std::size_t n,
                        std::size_t blocks_per_row, std::size_t m) noexcept;

struct Kernels {
    Backend backend;
    Quantizer quantize;
    Kernel<BlockQ4_1> q4;
    Kernel<BlockQ5_1> q5;
};

void quantize_scalar(const float*, BlockQ8_1*, std::size_t) noexcept;
extern const Kernels scalar;
#ifdef QGEMV_HAS_AVX2
void quantize_avx2(const float*, BlockQ8_1*, std::size_t) noexcept;
extern const Kernels avx2;
#endif
#ifdef QGEMV_HAS_VNNI
extern const Kernels vnni;
#endif

}  // namespace qgemv::detail
