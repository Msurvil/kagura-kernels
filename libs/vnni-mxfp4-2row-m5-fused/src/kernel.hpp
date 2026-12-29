// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp4/mxfp4.hpp>

namespace mxfp4::detail {

struct Projection {
    const Block* weights;
    const Block* up; // Non-null for a fused gate/up tile.
    const Q8* input;
    float* output;
    std::size_t rows;
    std::size_t blocks;
    std::size_t stride;
    std::size_t tokens;
    Rows tiling;
};

using Kernel = void (*)(const Projection&) noexcept;
void scalar(const Projection&) noexcept;
void avx2(const Projection&) noexcept;
void vnni(const Projection&) noexcept;
Kernel resolve(Backend) noexcept;

} // namespace mxfp4::detail
