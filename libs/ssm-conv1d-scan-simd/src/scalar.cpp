// SPDX-License-Identifier: MIT
#include "conv.hpp"
#include "delta.hpp"
#include "kernels.hpp"

namespace ssm_scan::detail {
namespace {

void recurrence(const Recurrence& p, float* h, const float* x, float* y) noexcept {
    const auto s = p.B.size();
    for (std::size_t d = 0; d < p.D.size(); ++d) {
        double sum = 0;
        for (std::size_t i = 0; i < s; ++i) {
            const auto j = d * s + i;
            h[j] = p.decay[j] * h[j] + p.B[i] * x[d];
            sum += static_cast<double>(p.C[i]) * h[j];
        }
        y[d] = static_cast<float>(sum + static_cast<double>(p.D[d]) * x[d]);
    }
}

void delta_head(const DeltaHead& head, float* state, float* out) noexcept {
    for (std::size_t j = 0; j < head.dv; ++j) delta_column(head, state, out, j);
}

} // namespace

constinit const Kernels scalar{conv<ScalarConv>, recurrence, delta<delta_head>};

} // namespace ssm_scan::detail
