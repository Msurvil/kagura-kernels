#include <dual_moe/gemv.hpp>

#include "lane.hpp"

#include <algorithm>

namespace dual_moe {
namespace {

template<class Dot>
void rows(float* out, int n, const std::uint8_t* weights, int stride, Dot dot) noexcept {
    for (int row = 0; row < n; ++row) {
        float lanes[32];
        for (int lane = 0; lane < 32; ++lane) {
            lanes[lane] = dot(weights + row * stride, lane);
        }
        for (int step = 16; step > 0; step /= 2) {
            for (int lane = 0; lane < step; ++lane) {
                lanes[lane] += lanes[lane + step];
            }
        }
        out[row] = lanes[0];
    }
}

} // namespace

bool gemv_cpu(const Batch& batch) noexcept {
    if (!valid(batch)) {
        return false;
    }
    const auto& s = batch.shape;
    const int k = s.columns();
    for (int r = 0; r < s.routes; ++r) {
        const int slot = batch.slots ? batch.slots[r] : r;
        for (int m = 0; m < s.m; ++m) {
            const std::size_t index = std::size_t(r) * s.m + m;
            float* out = batch.output + index * s.rows();
            if (slot < 0 || slot >= s.experts) {
                std::fill_n(out, s.rows(), 0.0f);
                continue;
            }
            const float* x = batch.input + (s.broadcast ? m : index) * k;
            if (slot < s.n_core) {
                const auto* w = batch.mx + slot * mx_matrix_bytes;
                rows(out, s.rows(), w, s.mx_stride(), [&](const auto* row, int lane) {
                    return s.packing == Packing::adjacent
                        ? detail::mx_lane<false>(row, x, k, lane)
                        : detail::mx_lane<true>(row, x, k, lane);
                });
            } else {
                const auto* w = batch.iq + (slot - s.n_core) * iq_matrix_bytes;
                rows(out, s.rows(), w, s.iq_stride(), [&](const auto* row, int lane) {
                    return detail::iq_lane(row, x, k, lane);
                });
            }
        }
    }
    return true;
}

} // namespace dual_moe
