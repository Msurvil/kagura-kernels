// SPDX-License-Identifier: MIT
#include "validation.hpp"

#include <mxfp8/format.hpp>

#include <cmath>

namespace mxfp8 {
namespace {

struct Tokens {
    float values[8];
};

// Model the warp's exact FMA chains and descending shuffle offsets. Iterate
// over columns in storage order so every weight is decoded once for all M.
Tokens project(Group g, int m, std::size_t row, std::size_t k) noexcept {
    Tokens lanes[32]{};
    const auto* weights = g.weights + row * k;
    const auto* scales = g.scales + row * (k / block_size);
    for (std::size_t block = 0; block < k; block += block_size) {
        const float scale = e8m0(scales[block / block_size]);
        for (std::size_t col = block; col < block + block_size; ++col) {
            auto& lane = lanes[(col / 16) % 32];
            const float w = e4m3fn(weights[col]) * scale;
            for (int token = 0; token < m; ++token) {
                lane.values[token] = std::fma(w, g.x[token * k + col], lane.values[token]);
            }
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        for (int lane = 0; lane < delta; ++lane) {
            for (int token = 0; token < m; ++token) {
                lanes[lane].values[token] += lanes[lane + delta].values[token];
            }
        }
    }
    return lanes[0];
}

void project_all(Group g, Shape s, int k, float* output) noexcept {
    for (int row = 0; row < s.n; ++row) {
        const auto result = project(g, s.m, row, k);
        for (int token = 0; token < s.m; ++token) {
            output[static_cast<std::size_t>(token) * s.n + row] = result.values[token];
        }
    }
}

} // namespace

bool fused_cpu(const Problem& p) noexcept {
    if (!detail::valid(p, false)) {
        return false;
    }
    const auto s = p.shape;
    for (int row = 0; row < s.n; ++row) {
        const auto a = project(p.wo_a, s.m, row, s.k_a);
        const auto b = project(p.wo_b, s.m, row, s.k_b);
        for (int token = 0; token < s.m; ++token) {
            const auto i = static_cast<std::size_t>(token) * s.n + row;
            p.y[i] = (a.values[token] + b.values[token]) + p.residual[i];
        }
    }
    return true;
}

bool unfused_cpu(const Problem& p, float* workspace, std::size_t count) noexcept {
    if (!detail::valid(p, false) || !detail::valid_workspace(p, workspace, count)) {
        return false;
    }
    const auto size = workspace_floats(p.shape) / 2;
    float* a = workspace;
    float* b = workspace + size;
    project_all(p.wo_a, p.shape, p.shape.k_a, a);
    project_all(p.wo_b, p.shape, p.shape.k_b, b);
    for (std::size_t i = 0; i < size; ++i) {
        p.y[i] = (a[i] + b[i]) + p.residual[i];
    }
    return true;
}

} // namespace mxfp8
