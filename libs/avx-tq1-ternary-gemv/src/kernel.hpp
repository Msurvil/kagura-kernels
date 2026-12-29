// SPDX-License-Identifier: MIT
#pragma once

#include <tq1/tq1.hpp>

namespace tq1::detail {

using Kernel = void(const BlockTQ1*, const BlockQ8*, float*, std::size_t,
                    std::size_t, std::size_t) noexcept;
Kernel scalar;
Kernel avx2;
Kernel avx_vnni;

// Decode a weight block once and share it across all M activation rows.
// Each block has its own pair of scales, so finish its integer dot before
// adding to the floating-point sum. The single-row path needs no scratch.
template<class Ops>
void run(const BlockTQ1* w, const BlockQ8* x, float* y, std::size_t m,
         std::size_t n, std::size_t blocks) noexcept {
    if (m == 1) {
        for (std::size_t r = 0; r < n; ++r) {
            float sum = 0;
            for (std::size_t b = 0; b < blocks; ++b, ++w) {
                const float scale = fp16_to_float(w->d) * x[b].d;
                const auto trits = Ops::decode(*w);
                sum += static_cast<float>(Ops::dot(trits, x[b].qs)) * scale;
            }
            y[r] = sum;
        }
        return;
    }

    for (std::size_t r = 0; r < n; ++r) {
        float sums[max_batch]{};
        for (std::size_t b = 0; b < blocks; ++b, ++w) {
            const float d = fp16_to_float(w->d);
            const auto trits = Ops::decode(*w);
            for (std::size_t i = 0; i < m; ++i) {
                const BlockQ8& a = x[i * blocks + b];
                sums[i] += static_cast<float>(Ops::dot(trits, a.qs)) * (d * a.d);
            }
        }
        for (std::size_t i = 0; i < m; ++i) y[i * n + r] = sums[i];
    }
}

}  // namespace tq1::detail
