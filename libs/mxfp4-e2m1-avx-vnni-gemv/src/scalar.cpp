// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <cmath>

namespace mxfp4::detail {
namespace {
float dot(MatrixView w, std::size_t row, const float* x) noexcept {
    const auto* weights = w.blocks.data() + row * w.stride_blocks;
    float sum = 0;
    for (std::size_t k = 0; k < w.cols / block_size; ++k) {
        const auto& b = weights[k];
        const float scale = 0.5f * e8m0_scale(b.e8m0);
        for (std::size_t j = 0; j < 16; ++j)
            sum += x[j] * (scale * e2m1_x2[b.qs[j] & 15]);
        for (std::size_t j = 0; j < 16; ++j)
            sum += x[j + 16] * (scale * e2m1_x2[b.qs[j] >> 4]);
        x += block_size;
    }
    return sum;
}

void project(MatrixView w, std::size_t M, InputView x, OutputView y, Q8Block*) noexcept {
    for (std::size_t m = 0; m < M; ++m)
        for (std::size_t r = 0; r < w.rows; ++r)
            y.values[m * y.stride + r] = dot(w, r, x.values.data() + m * x.stride);
}

void expert(const Mxfp4ExpertView& e, std::size_t M, InputView x, OutputView y,
            float* hidden, Q8Block*) noexcept {
    for (std::size_t m = 0; m < M; ++m) {
        const float* token = x.values.data() + m * x.stride;
        for (std::size_t r = 0; r < e.I; ++r) {
            const float gate = dot(e.gate, r, token);
            const float up = dot(e.up, r, token);
            hidden[m * e.I + r] = (gate / (1.0f + std::exp(-gate))) * up;
        }
    }
    project(e.down, M, {{hidden, M * e.I}, e.I}, y, nullptr);
}
} // namespace

const Kernels scalar{project, expert};
} // namespace mxfp4::detail
