// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp4/mxfp4.hpp>

namespace mxfp4::detail {

// Symmetric Q8 activations with one FP32 scale per group of 32.
struct Q8Block {
    float scale;
    std::int8_t qs[block_size];
};
static_assert(alignof(Q8Block) == alignof(float) && sizeof(Q8Block) == 36);

struct Kernels {
    void (*gemv)(MatrixView, std::size_t, InputView, OutputView, Q8Block*) noexcept;
    void (*forward)(const Mxfp4ExpertView&, std::size_t, InputView, OutputView,
                    float*, Q8Block*) noexcept;
};

extern const Kernels scalar;
extern const Kernels avx2;
extern const Kernels vnni;

} // namespace mxfp4::detail
