// SPDX-License-Identifier: MIT
#pragma once

#include "iq_quant/fused_swiglu_q8.hpp"

#include <algorithm>
#include <limits>

namespace iq_quant::detail {

struct Kernels {
    void (*fused)(const float*, const float*, BlockQ8K*, std::size_t) noexcept;
    void (*swiglu)(const float*, const float*, float*, std::size_t) noexcept;
    void (*quantize)(const float*, BlockQ8K*, std::size_t) noexcept;
};

extern const Kernels scalar;
extern const Kernels avx2;

// For nonzero tiles. The float nearest FLT_MAX/127 would overflow on decoding
// code 127. Use the preceding representable scale at that one extreme.
inline float block_scale(float amax) noexcept {
    constexpr float largest = 0x1.020406p+121f;
    return std::clamp(amax / 127.0f, std::numeric_limits<float>::denorm_min(), largest);
}

} // namespace iq_quant::detail
