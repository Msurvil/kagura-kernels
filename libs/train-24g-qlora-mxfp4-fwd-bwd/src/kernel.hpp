#pragma once

#include "qlora/qlora.hpp"

#include <algorithm>
#include <cmath>

namespace qlora::detail {

inline constexpr std::size_t tile_size = 8;

template<Adapter T>
struct Job {
    using Real = Compute<T>;
    Shape shape;
    Real gain;
    Weights<T> w;
    const Real* x;
    Real* ax;
    Real* y; // Null for backward
    const Real* dy;
    Gradients<Real> grads;
};

template<Adapter T>
void run_native(const Job<T>& job, bool vectorize) noexcept;

template<class Real>
inline Real reduce_lanes(const Real* p) noexcept {
    const Real even = (p[0] + p[4]) + (p[2] + p[6]);
    const Real odd = (p[1] + p[5]) + (p[3] + p[7]);
    return even + odd;
}

template<class Ops, Adapter T>
void run(const Job<T>& job) noexcept {
    using Real = Compute<T>;
    const auto [n, k, r, batch] = job.shape;
    const auto [base, a, b] = job.w;
    const auto stride = job.shape.blocks_per_row();

    for (std::size_t s = 0; s < batch; ++s)
        for (std::size_t q = 0; q < r; ++q)
            job.ax[s * r + q] = Ops::dot(a.data() + q * k, job.x + s * k, k);

    if (job.y) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t first = 0; first < batch; first += tile_size) {
                const auto count = std::min(batch - first, tile_size);
                Real sums[tile_size];
                Ops::forward_row(base.data() + i * stride, job.x + first * k, k, count, sums);
                for (std::size_t t = 0; t < count; ++t) {
                    const auto s = first + t;
                    const Real adapter = Ops::dot(b.data() + i * r, job.ax + s * r, r);
                    job.y[s * n + i] = std::fma(job.gain, adapter, sums[t]);
                }
            }
        }
        return;
    }

    const auto [da, db, dx] = job.grads;
    Real* const v = job.ax + batch * r;
    std::fill_n(v, batch * r, Real{});
    std::fill(da.begin(), da.end(), Real{});
    std::fill(db.begin(), db.end(), Real{});
    std::fill(dx.begin(), dx.end(), Real{});

    // Stream rows in order, accumulating W^T dy directly into dx.
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t first = 0; first < batch; first += tile_size) {
            Ops::backward_row(base.data() + i * stride, job.dy + first * n + i,
                              dx.data() + first * k, n, k, std::min(batch - first, tile_size));
        }
        for (std::size_t s = 0; s < batch; ++s) {
            const Real d = job.dy[s * n + i];
            Ops::add(v + s * r, b.data() + i * r, d, r);
            Ops::add(db.data() + i * r, job.ax + s * r, job.gain * d, r);
        }
    }

    for (std::size_t s = 0; s < batch; ++s) {
        for (std::size_t q = 0; q < r; ++q) {
            const Real d = job.gain * v[s * r + q];
            Ops::add(da.data() + q * k, job.x + s * k, d, k);
            Ops::add(dx.data() + s * k, a.data() + q * k, d, k);
        }
    }
}

} // namespace qlora::detail
