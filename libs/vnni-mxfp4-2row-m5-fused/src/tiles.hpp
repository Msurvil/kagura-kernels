// SPDX-License-Identifier: MIT
#pragma once

#include "kernel.hpp"
#include <cmath>

namespace mxfp4::detail {
namespace {

inline float swiglu(float gate, float up) noexcept {
    // Avoid rounding exp(gate) to a subnormal before multiplying by
    // gate and up. At this magnitude 1 + exp(gate) rounds to 1 even in double.
    if (gate < -80.0f) {
        const auto g = static_cast<double>(gate);
        return static_cast<float>(g * up * std::exp(g));
    }
    const float e = std::exp(-std::abs(gate));
    const float silu = gate < 0 ? gate * e / (1 + e) : gate / (1 + e);
    return silu * up;
}

template<int R, int M>
struct Result {
    float values[R][M];
};

// Keep the two reductions separate so each can use the full register file.
// No gate or up matrix is stored between the two projections.
template<class Dot, int R, int M>
void tile(const Projection& p, std::size_t row) noexcept {
    const auto offset = row * p.blocks;
    Result<R, M> gate;
    Dot::compute(p.weights + offset, p.input, p.blocks, gate);
    if (p.up) {
        Result<R, M> up;
        Dot::compute(p.up + offset, p.input, p.blocks, up);
        for (int r = 0; r < R; ++r)
            for (int m = 0; m < M; ++m)
                gate.values[r][m] = swiglu(gate.values[r][m], up.values[r][m]);
    }
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m)
            p.output[m * p.stride + row + r] = gate.values[r][m];
}

template<class Dot, int M>
void run_rows(const Projection& p) noexcept {
    std::size_t row = 0;
    if (p.tiling == Rows::two) {
        for (; row + 1 < p.rows; row += 2) tile<Dot, 2, M>(p, row);
    }
    for (; row < p.rows; ++row) tile<Dot, 1, M>(p, row);
}

template<class Dot>
void run_tiles(const Projection& p) noexcept {
    switch (p.tokens) {
    case 1: return run_rows<Dot, 1>(p);
    case 2: return run_rows<Dot, 2>(p);
    case 3: return run_rows<Dot, 3>(p);
    case 4: return run_rows<Dot, 4>(p);
    case 5: return run_rows<Dot, 5>(p);
    case 6: return run_rows<Dot, 6>(p);
    case 7: return run_rows<Dot, 7>(p);
    case 8: return run_rows<Dot, 8>(p);
    }
}

} // namespace
} // namespace mxfp4::detail
