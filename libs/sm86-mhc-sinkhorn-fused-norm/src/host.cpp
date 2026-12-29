// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mhc {
namespace {

void check(bool ok) {
    if (!ok) throw std::invalid_argument("invalid mHC configuration or buffer");
}

// Reproduce a 32-lane shuffle-down reduction, followed by a warp of sums.
template<int N, class R>
R reduce(R* p) {
    for (int d = N / 2; d; d /= 2)
        for (int i = 0; i < d; ++i) p[i] += p[i + d];
    return p[0];
}

template<class R>
R inverse_rms(Config c, R* partial) {
    constexpr int warps = detail::threads / 32;
    R sums[warps];
    for (int w = 0; w < warps; ++w) sums[w] = reduce<32>(partial + w * 32);
    return R(1) / std::sqrt(reduce<warps>(sums) / R(c.h) + R(c.eps));
}

template<class T>
void normalize(Config c, const Compute<T>* row, const T* weight, T* out,
               Compute<T> scale) {
    for (int j = 0; j < c.h; ++j)
        out[j] = T((row[j] * scale) * Compute<T>(weight[j]));
}

template<class T>
Compute<T> collapse(const T* x, int h, const Compute<T>* pre) {
    using R = Compute<T>;
    return detail::dot(pre, R(x[0]), R(x[h]), R(x[2 * h]), R(x[3 * h]));
}

}  // namespace

template<class T>
void mhc_sinkhorn_pre_rmsnorm(Config c, const Layer<Compute<T>>& layer, Pre<T> io) {
    check(detail::valid(c, io));
    *io.h_res = sinkhorn(layer.logits, c.sinkhorn_iters);
    using R = Compute<T>;
    R row[max_hidden];
    for (int m = 0; m < c.m; ++m) {
        R partial[detail::threads]{};
        const T* x = io.x + m * 4 * c.h;
        for (int tile = 0; tile < c.h; tile += detail::threads) {
            const int count = std::min(detail::threads, c.h - tile);
            for (int lane = 0; lane < count; ++lane) {
                const R v = collapse(x + tile + lane, c.h, layer.alpha_pre);
                row[tile + lane] = v;
                partial[lane] += v * v;
            }
        }
        normalize(c, row, io.weight, io.normalized + m * c.h, inverse_rms(c, partial));
    }
}

template<class T>
void mhc_post_expand_residual(Config c, const Layer<Compute<T>>& layer, Post<T> io) {
    check(detail::valid(c, io));
    using R = Compute<T>;
    for (int m = 0; m < c.m; ++m) {
        // Each feature is independent even when x and y alias exactly.
#if defined(__clang__)
#pragma clang loop vectorize(assume_safety)
#elif defined(__GNUC__)
#pragma GCC ivdep
#elif defined(_MSC_VER)
#pragma loop(ivdep)
#endif
        for (int j = 0; j < c.h; ++j) {
            const int base = m * 4 * c.h + j;
            const T* x = io.x + base;
            const R x0 = R(x[0]), x1 = R(x[c.h]), x2 = R(x[2 * c.h]), x3 = R(x[3 * c.h]);
            const R branch = R(io.branch_out[m * c.h + j]);
            for (int i = 0; i < 4; ++i) {
                const R mixed = detail::dot(io.h_res->data + 4 * i, x0, x1, x2, x3);
                io.y[base + i * c.h] = T(mixed + layer.alpha_post[i] * branch);
            }
        }
    }
}

template<class T>
void split_pre(Config c, const Layer<Compute<T>>& layer, Pre<T> io, Compute<T>* collapsed) {
    check(detail::valid(c, io) && collapsed);
    using R = Compute<T>;
    *io.h_res = sinkhorn(layer.logits, c.sinkhorn_iters);
    for (int m = 0; m < c.m; ++m)
        for (int j = 0; j < c.h; ++j)
            collapsed[m * c.h + j] = collapse(io.x + m * 4 * c.h + j, c.h, layer.alpha_pre);
    for (int m = 0; m < c.m; ++m) {
        const R* row = collapsed + m * c.h;
        R partial[detail::threads]{};
        for (int tile = 0; tile < c.h; tile += detail::threads)
            for (int lane = 0; lane < std::min(detail::threads, c.h - tile); ++lane)
                partial[lane] += row[tile + lane] * row[tile + lane];
        normalize(c, row, io.weight, io.normalized + m * c.h, inverse_rms(c, partial));
    }
}

template<class T>
void split_post(Config c, const Layer<Compute<T>>& layer, Post<T> io, Compute<T>* mixed) {
    check(detail::valid(c, io) && mixed);
    using R = Compute<T>;
    for (int m = 0; m < c.m; ++m) {
        const T* x = io.x + m * 4 * c.h;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < c.h; ++j)
                mixed[(m * 4 + i) * c.h + j] =
                    collapse(x + j, c.h, io.h_res->data + 4 * i);
    }
    for (int m = 0; m < c.m; ++m)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < c.h; ++j) {
                const int idx = (m * 4 + i) * c.h + j;
                io.y[idx] = T(mixed[idx] + layer.alpha_post[i] * R(io.branch_out[m * c.h + j]));
            }
}

#define MHC_INSTANTIATE(T, R)                                                   \
    template void mhc_sinkhorn_pre_rmsnorm(Config, const Layer<R>&, Pre<T>);     \
    template void mhc_post_expand_residual(Config, const Layer<R>&, Post<T>);    \
    template void split_pre(Config, const Layer<R>&, Pre<T>, R*);                \
    template void split_post(Config, const Layer<R>&, Post<T>, R*)

MHC_INSTANTIATE(BFloat16, float);
MHC_INSTANTIATE(float, float);
MHC_INSTANTIATE(double, double);

#undef MHC_INSTANTIATE
}  // namespace mhc
