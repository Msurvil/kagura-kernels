// SPDX-License-Identifier: MIT
#include "fused_swiglu/moe.hpp"

#include <algorithm>
#include <cmath>

namespace fused_swiglu {
namespace {

template<class Operation>
void visit(const ExpertView& e, Operation operation) noexcept {
    if (e.format == Format::iq2_xxs) {
        operation(static_cast<const BlockIQ2XXS*>(e.w13), static_cast<const BlockIQ2XXS*>(e.w2));
    } else {
        operation(static_cast<const BlockIQ1S*>(e.w13), static_cast<const BlockIQ1S*>(e.w2));
    }
}

template<class Block>
float scalar_row(const Block* row, const float* x, int width) noexcept {
    float acc = 0;
    for (int col = 0; col < width; ++col) {
        acc += x[col] * weight(row[col / block_size], col % block_size);
    }
    return acc;
}

template<class Block>
float dot(const Block* row, const float* x, int blocks, float acc = 0) noexcept {
    alignas(64) float values[block_size];
    for (int b = 0; b < blocks; ++b) {
        decode(row[b], values);
        for (int k = 0; k < block_size; ++k) acc += x[k] * values[k];
        x += block_size;
    }
    return acc;
}

void project(const ExpertView& e, Shape s, const float* x, float* tile,
             int first, int count) noexcept {
    visit(e, [&](const auto* w13, const auto*) {
        const auto stride = std::size_t(s.h / block_size);
        const auto* gate = w13 + first * stride;
        const auto* up = gate + s.matrix_blocks();
        for (int j = 0; j < count; ++j) {
            const float a = dot(gate + j * stride, x, s.h / block_size);
            const float b = dot(up + j * stride, x, s.h / block_size);
            tile[j] = (a / (1.f + std::exp(-a))) * b;
        }
    });
}

void down(const ExpertView& e, Shape s, const float* tile, float* y,
          int first, int count) noexcept {
    visit(e, [&](const auto*, const auto* w2) {
        const auto stride = std::size_t(s.i / block_size);
        for (int j = 0; j < s.h; ++j) {
            const auto* row = w2 + j * stride + first / block_size;
            y[j] = dot(row, tile, count / block_size, first ? y[j] : 0.f);
        }
    });
}

bool fits(const Plan& plan, Input x, Output inter, Output y) noexcept {
    return plan.valid() && x.size() >= plan.shape.io_size() &&
           inter.size() >= plan.shape.inter_size() && y.size() >= plan.shape.io_size();
}

} // namespace

bool reference(const Plan& plan, Input x, Output inter, Output y) noexcept {
    if (!fits(plan, x, inter, y)) return false;
    const auto s = plan.shape;
    for (int t = 0; t < s.m; ++t) {
        visit(plan.experts[t], [&](const auto* w13, const auto* w2) {
            const auto* input = x.data() + std::size_t(t) * s.h;
            auto* hidden = inter.data() + std::size_t(t) * s.i;
            for (int j = 0; j < s.i; ++j) {
                const auto* row = w13 + std::size_t(j) * (s.h / block_size);
                const float gate = scalar_row(row, input, s.h);
                const float up = scalar_row(row + s.matrix_blocks(), input, s.h);
                hidden[j] = (gate / (1.f + std::exp(-gate))) * up;
            }
            for (int j = 0; j < s.h; ++j) {
                const auto* row = w2 + std::size_t(j) * (s.i / block_size);
                y[std::size_t(t) * s.h + j] = scalar_row(row, hidden, s.i);
            }
        });
    }
    return true;
}

bool gemv_w13_swiglu(const Plan& plan, Input x, Output inter) noexcept {
    const auto s = plan.shape;
    if (!plan.valid() || x.size() < s.io_size() || inter.size() < s.inter_size()) return false;
    for (int t = 0; t < s.m; ++t) {
        project(plan.experts[t], s, x.data() + std::size_t(t) * s.h,
                inter.data() + std::size_t(t) * s.i, 0, s.i);
    }
    return true;
}

bool gemv_w2(const Plan& plan, Input inter, Output y) noexcept {
    const auto s = plan.shape;
    if (!plan.valid() || inter.size() < s.inter_size() || y.size() < s.io_size()) return false;
    for (int t = 0; t < s.m; ++t) {
        down(plan.experts[t], s, inter.data() + std::size_t(t) * s.i,
             y.data() + std::size_t(t) * s.h, 0, s.i);
    }
    return true;
}

bool unfused(const Plan& plan, Input x, Output inter, Output y) noexcept {
    return fits(plan, x, inter, y) && gemv_w13_swiglu(plan, x, inter) && gemv_w2(plan, inter, y);
}

bool fused(const Plan& plan, Input x, Output y) noexcept {
    const auto s = plan.shape;
    if (!plan.valid() || x.size() < s.io_size() || y.size() < s.io_size()) return false;
    alignas(64) float tile[tile_elements];
    for (int start = 0; start < s.m; start += token_tile) {
        const int tokens = std::min(token_tile, s.m - start);
        for (int first = 0; first < s.i;) {
            const int count = std::min(tile_width, s.i - first);
            for (int t = 0; t < tokens; ++t) {
                const auto offset = std::size_t(start + t) * s.h;
                project(plan.experts[start + t], s, x.data() + offset,
                        tile + t * tile_width, first, count);
            }
            for (int t = 0; t < tokens; ++t) {
                const auto offset = std::size_t(start + t) * s.h;
                down(plan.experts[start + t], s, tile + t * tile_width,
                     y.data() + offset, first, count);
            }
            first += count;
        }
    }
    return true;
}

} // namespace fused_swiglu
