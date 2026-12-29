// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mhc {
namespace {

template<class R>
R sum4(const R* v, int stride = 1) {
    return (v[0] + v[stride]) + (v[2 * stride] + v[3 * stride]);
}

// Columns already have unit mass. Remove the excess from each overfull
// row in proportion to its entries, then distribute each column's pool
// to underfull rows in proportion to their deficits. This keeps entries
// nonnegative and preserves column sums, even for almost disjoint support.
template<class R>
void balance(Matrix<R>& a) {
    R excess[4], deficit[4];
    for (int i = 0; i < 4; ++i) {
        const R s = sum4(a.data + 4 * i);
        excess[i] = s > 1 ? (s - 1) / s : 0;
        deficit[i] = std::max(R(0), 1 - s);
    }
    const R total = sum4(deficit);
    if (total <= R(1e-6)) return;
    for (int j = 0; j < 4; ++j) {
        R removed[4];
        for (int i = 0; i < 4; ++i)
            removed[i] = a.data[4 * i + j] * excess[i];
        const R pool = sum4(removed);
        for (int i = 0; i < 4; ++i) {
            R& v = a.data[4 * i + j];
            v = (v - removed[i]) + (deficit[i] / total) * pool;
        }
    }
}

}  // namespace

template<class R>
Matrix<R> sinkhorn(const Matrix<R>& logits, int iters, Projection mode) {
    if (iters < min_iters || iters > max_iters)
        throw std::invalid_argument("sinkhorn_iters must be in [4,20]");
    Matrix<R> a;
    // A row-wise shift cancels in the first normalization.
    for (int i = 0; i < 16; i += 4) {
        const R maximum = *std::max_element(logits.data + i, logits.data + i + 4);
        for (int j = i; j < i + 4; ++j) {
            const R x = logits.data[j] - maximum;
            if constexpr (std::is_same_v<R, float>)
                a.data[j] = detail::shifted_exp(x);
            else
                a.data[j] = std::exp(x);
        }
    }
    for (int k = 0; k < iters; ++k) {
        for (int i = 0; i < 16; i += 4) {
            const R s = sum4(a.data + i);
            for (int j = i; j < i + 4; ++j)
                a.data[j] /= s;
        }
        for (int j = 0; j < 4; ++j) {
            const R s = sum4(a.data + j, 4);
            // Direct division avoids overflowing the reciprocal of a
            // subnormal sum. Restore support if the whole column underflows.
            for (int i = j; i < 16; i += 4)
                a.data[i] = s > 0 ? a.data[i] / s : R(0.25);
        }
    }
    if (mode == Projection::balanced) balance(a);
    return a;
}

template Matrix<float> sinkhorn(const Matrix<float>&, int, Projection);
template Matrix<double> sinkhorn(const Matrix<double>&, int, Projection);

}  // namespace mhc
