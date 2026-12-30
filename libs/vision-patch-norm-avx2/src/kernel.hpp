#pragma once

#include "vision_patch_norm/preprocess.hpp"

namespace vision_patch_norm::detail {

// The first sample is the origin for weighted differences. This makes
// constant colors exact even if the normalized coefficients sum to 1 +/- ulp.
struct alignas(double) Window {
    std::size_t first;
    std::size_t count;
    const double* weights;
};

struct Row {
    const std::uint8_t* source; // First contributing row, at the ROI's left edge.
    std::size_t stride;
    std::size_t samples; // Interleaved RGB values in a source row.
    Window vertical;
    double* filtered; // One interleaved row, plus one padding element.
    const Window* horizontal;
    const Options& options;
    std::size_t block_width;
    std::size_t plane_size;
};

using Kernel = void (*)(const Row&, void*) noexcept;

Kernel scalar_kernel(bool bf16) noexcept;
Kernel avx2_kernel(bool bf16, bool scalar) noexcept;

} // namespace vision_patch_norm::detail
