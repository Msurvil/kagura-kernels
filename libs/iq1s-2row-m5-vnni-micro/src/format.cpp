// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include <algorithm>
#include <cmath>

namespace iq1s {
alignas(64) const std::int32_t pairs[2048] = {
#include "pairs.inc"
};

namespace {
inline int index(const BlockIQ1S& w, int s, int j) noexcept {
    return w.qs[4*s+j] | (((w.qh[s] >> (3*j)) & 7) << 8);
}
inline int scale(std::uint16_t h) noexcept { return 1 + 2 * ((h >> 12) & 7); }
inline int delta(std::uint16_t h) noexcept { return (h & 0x8000) ? -1 : 1; }
} // namespace

void dequantize(const BlockIQ1S& w, std::span<float, QK_K> dst) noexcept {
    const float d = fp16_to_float(w.d) * 0.125f;
    for (int s = 0; s < 8; ++s) {
        for (int j = 0; j < 4; ++j) {
            int code = pairs[index(w,s,j)];
            for (int k = 0; k < 8; ++k, code >>= 4) {
                const int v = 8 * ((code & 15) - 1) + delta(w.qh[s]);
                dst[static_cast<std::size_t>(32*s + 8*j + k)] =
                    d * static_cast<float>(scale(w.qh[s]) * v);
            }
        }
    }
}

bool quantize(std::span<const float> src, std::span<Q8_K> dst) noexcept {
    if (src.empty() || dst.size() < blocks_for(src.size())) return false;
    while (!src.empty()) {
        const auto part = src.first(std::min(src.size(), QK_K));
        auto& q = dst.front();
        float peak = 0.0f;
        for (float v : part) {
            if (!std::isfinite(v)) return false;
            if (std::abs(v) > std::abs(peak)) peak = v;
        }
        q = {};
        if (peak != 0.0f) {
            // Map the signed extremum to -127. Divide first for subnormal inputs.
            q.d = peak / -127.0f;
            const float inv = -127.0f / peak;
            for (std::size_t i = 0; i < part.size(); ++i) {
                const float v = std::isfinite(inv) ? part[i] * inv : (part[i] / peak) * -127.0f;
                q.qs[i] = static_cast<std::int8_t>(std::nearbyint(v));
            }
            for (std::size_t s = 0; s < 16; ++s) {
                int sum = 0;
                for (std::size_t i = 0; i < 16; ++i) sum += q.qs[16*s+i];
                q.bsums[s] = static_cast<std::int16_t>(sum);
            }
        }
        src = src.subspan(part.size());
        dst = dst.subspan(1);
    }
    return true;
}

namespace detail {
namespace {
// Independent integer oracle. Include the signed eighth directly in each weight.
template<int M, bool Two>
void reference(const BlockIQ1S* a, const BlockIQ1S* b, const Q8_K* x,
               std::size_t n, float* ya, float* yb) noexcept {
    for (int r = 0; r < (Two ? 2 : 1); ++r) {
        const auto* w = r ? b : a;
        auto* y = r ? yb : ya;
        std::fill_n(y, M, 0.0f);
        for (std::size_t k = 0; k < n; ++k) {
            int dot[M]{};
            for (int s = 0; s < 8; ++s) {
                const auto h = w[k].qh[s];
                for (int j = 0; j < 4; ++j) {
                    int code = pairs[index(w[k],s,j)];
                    for (int i = 0; i < 8; ++i, code >>= 4) {
                        const int v = scale(h) * (8 * ((code & 15) - 1) + delta(h));
                        for (std::size_t t = 0; t < M; ++t)
                            dot[t] += v * x[t*n+k].qs[32*s + 8*j + i];
                    }
                }
            }
            const float d = fp16_to_float(w[k].d) * 0.125f;
            for (std::size_t t = 0; t < M; ++t)
                y[t] += static_cast<float>(dot[t]) * (d * x[t*n+k].d);
        }
    }
}
} // namespace
Kernels scalar(std::size_t m) noexcept {
    return specialize(m, []<int M> { return Kernels{reference<M,false>, reference<M,true>}; });
}
} // namespace detail
} // namespace iq1s
