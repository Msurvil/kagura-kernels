// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace lmhead::detail {
namespace {

float sum_lanes(const float* a) noexcept {
    return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
}

float dot(const Inputs& in, std::size_t v, std::size_t m) noexcept {
    float lane[8]{};
    if (in.packed_states) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const auto& w = in.quantized[v * blocks_per_row + b];
            const auto& x = in.packed_states[m * blocks_per_row + b];
            const float scale = decode_scale(w.scale) * in.state_scales[m * blocks_per_row + b];
            for (std::size_t i = 0; i < 8; ++i) {
                int sum = 0;
                for (std::size_t j = i * 4; j < i * 4 + 4; ++j)
                    sum += w.codes[j] * x.codes[j];
                lane[i] = std::fma(static_cast<float>(sum), scale, lane[i]);
            }
        }
    } else {
        const auto* x = in.states + m * hidden_size;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const auto index = v * blocks_per_row + b;
            const float scale = in.quantized ? decode_scale(in.quantized[index].scale) : 0;
            for (std::size_t j = 0; j < block_size; ++j) {
                const auto k = b * block_size + j;
                const float w = in.quantized ? scale * in.quantized[index].codes[j]
                                             : in.bfloat[v * hidden_size + k].value();
                lane[j % 8] = std::fma(w, x[k], lane[j % 8]);
            }
        }
    }
    return sum_lanes(lane);
}
} // namespace

void scalar(const Inputs& in, std::size_t begin, std::size_t end, Partial* out) noexcept {
    for (std::size_t v = begin; v < end; ++v)
        for (std::size_t m = 0; m < in.batch; ++m) out[m].add(v, dot(in, v, m));
}
} // namespace lmhead::detail
