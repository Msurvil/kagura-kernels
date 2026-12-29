// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include <avx_iq1m/grid.hpp>

namespace avx_iq1m::detail {

void scalar(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* p = row_ptr(w, r);
        float total[max_batch]{};
        for (std::size_t k = 0; k < blocks; ++k, p += sizeof(BlockIQ1M)) {
            const float d = block_scale(p + 48) * 0.125f;
            int dot[max_batch]{};
            for (unsigned g = 0; g < 16; ++g) {
                const int scale = 2 * static_cast<int>(scale_code(p + 48, g)) + 1;
                const unsigned hi = p[32 + g];
                const auto& a = iq1s_grid[p[2*g] + ((hi & 7) << 8)];
                const auto& b = iq1s_grid[p[2*g+1] + ((hi & 112) << 4)];
                const int da = (hi & 8) ? -1 : 1;
                const int db = (hi & 128) ? -1 : 1;
                for (std::size_t t = 0; t < m; ++t) {
                    const auto* q = x[t * blocks + k].qs + 16 * g;
                    int partial = 0;
                    for (unsigned j = 0; j < 8; ++j) {
                        partial += (8 * a[j] + da) * q[j] + (8 * b[j] + db) * q[j + 8];
                    }
                    dot[t] += partial * scale;
                }
            }
            for (std::size_t t = 0; t < m; ++t)
                total[t] += (d * x[t * blocks + k].d) * static_cast<float>(dot[t]);
        }
        for (std::size_t t = 0; t < m; ++t) y[t * w.rows + r] = total[t];
    }
}

} // namespace avx_iq1m::detail
