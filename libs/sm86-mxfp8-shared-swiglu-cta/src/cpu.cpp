#include "mxfp8/swiglu.hpp"
#include "validate.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace mxfp8 {
namespace {

constexpr auto lookup = [] {
    std::array<float, 256> values{};
    for (unsigned i = 0; i < values.size(); ++i)
        values[i] = e4m3fn(static_cast<std::uint8_t>(i));
    return values;
}();

double dot64(Matrix w, int row, const float* x) noexcept {
    double sum = 0;
    for (int k = 0; k < hidden; k += block) {
        const int base = row * hidden + k;
        const double scale = e8m0(w.exponents[base / block]);
        for (int j = 0; j < block; ++j)
            sum += x[k + j] * (scale * lookup[w.values[base + j]]);
    }
    return sum;
}

// Reuse each decoded coefficient across tokens. The stride selects the small
// stack tile for fusion or the full caller-owned workspace for two_pass.
template<int M>
void activate(const Problem& p, int start, float* a, int stride) noexcept {
    const auto& g = p.weights.gate;
    const auto& u = p.weights.up;
    for (int i = 0; i < tile; ++i) {
        float gate[M]{}, up[M]{};
        for (int k = 0; k < hidden; k += block) {
            const int base = (start + i) * hidden + k;
            const float gs = e8m0(g.exponents[base / block]);
            const float us = e8m0(u.exponents[base / block]);
            for (int j = 0; j < block; ++j) {
                const float gv = gs * lookup[g.values[base + j]];
                const float uv = us * lookup[u.values[base + j]];
                for (int m = 0; m < M; ++m) {
                    const float x = p.input[m * hidden + k + j];
                    gate[m] += x * gv;
                    up[m] += x * uv;
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            const float v = gate[m];
            a[m * stride + i] = (v / (1.0f + std::exp(-v))) * up[m];
        }
    }
}

template<int M>
void project(const Problem& p, int start, const float* a, int stride) noexcept {
    const auto& w = p.weights.down;
    for (int h = 0; h < hidden; ++h) {
        float sums[M]{};
        const float scale = e8m0(w.exponents[down_scale_index(h, start)]);
        const auto base = down_index(h, start);
        for (int i = 0; i < tile; ++i) {
            const float v = scale * lookup[w.values[base + i]];
            for (int m = 0; m < M; ++m) sums[m] += v * a[m * stride + i];
        }
        for (int m = 0; m < M; ++m) p.output[m * hidden + h] += sums[m];
    }
}

template<int M>
void compute(const Problem& p, float* scratch) noexcept {
    std::fill(p.output.begin(), p.output.end(), 0.0f);
    if (scratch) {
        for (int i = 0; i < intermediate; i += tile) activate<M>(p, i, scratch + i, intermediate);
        for (int i = 0; i < intermediate; i += tile) project<M>(p, i, scratch + i, intermediate);
    } else {
        float a[M * tile];
        for (int i = 0; i < intermediate; i += tile) {
            activate<M>(p, i, a, tile);
            project<M>(p, i, a, tile);
        }
    }
}

bool run(const Problem& p, std::span<float> scratch, bool split) noexcept {
    if (!detail::valid(p, scratch, split)) return false;
    using Runner = void (*)(const Problem&, float*) noexcept;
    static constexpr Runner runners[]{compute<1>, compute<2>, compute<3>, compute<4>,
                                      compute<5>, compute<6>, compute<7>, compute<8>};
    runners[p.tokens - 1](p, scratch.data());
    return true;
}

} // namespace

bool reference(const Problem& p) noexcept {
    if (!detail::valid(p, {}, false)) return false;
    for (int m = 0; m < p.tokens; ++m) {
        const float* x = p.input.data() + m * hidden;
        double a[intermediate];
        for (int i = 0; i < intermediate; ++i) {
            const double g = dot64(p.weights.gate, i, x);
            a[i] = g / (1.0 + std::exp(-g)) * dot64(p.weights.up, i, x);
        }
        for (int h = 0; h < hidden; ++h) {
            double sum = 0;
            for (int i = 0; i < intermediate; i += block) {
                const double scale = e8m0(p.weights.down.exponents[down_scale_index(h, i)]);
                for (int j = 0; j < block; ++j) {
                    const double v = lookup[p.weights.down.values[down_index(h, i + j)]];
                    sum += scale * v * a[i + j];
                }
            }
            p.output[m * hidden + h] = static_cast<float>(sum);
        }
    }
    return true;
}

bool fused(const Problem& p) noexcept { return run(p, {}, false); }

bool two_pass(const Problem& p, std::span<float> workspace) noexcept {
    return run(p, workspace, true);
}

} // namespace mxfp8
