// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp4/q8_cache.hpp>

namespace mxfp4::detail {

using Quantize = void(const float* input, std::size_t tokens, std::size_t width,
                      std::size_t stride, BlockQ8_32* dst) noexcept;
using Apply = void(const BlockQ8_32* cache, std::size_t tokens, std::size_t pitch,
                   const BlockMXFP4* weights, std::size_t rows, float* output) noexcept;

Quantize quantize_scalar;
Apply apply_scalar;
#if defined(MXFP4_X86)
Quantize quantize_avx2;
Apply apply_avx2;
Apply apply_vnni;
#endif

}  // namespace mxfp4::detail
