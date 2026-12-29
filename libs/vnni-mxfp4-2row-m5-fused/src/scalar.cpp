// SPDX-License-Identifier: MIT
#include "tiles.hpp"

namespace mxfp4::detail {
namespace {

struct Scalar {
    template<int R, int M>
    static void compute(const Block* w, const Q8* q, std::size_t n, Result<R, M>& out) noexcept {
        out = {};
        for (std::size_t b = 0; b < n; ++b, q += M) {
            for (int r = 0; r < R; ++r) {
                const auto& block = w[r * n + b];
                int sums[M]{};
                for (int j = 0; j < 16; ++j) {
                    const auto byte = block.data[j];
                    const int lo = static_cast<int>(2 * e2m1(byte));
                    const int hi = static_cast<int>(2 * e2m1(byte >> 4));
                    for (int m = 0; m < M; ++m)
                        sums[m] += lo * q[m].lanes[j] + hi * q[m].lanes[j + 16];
                }
                const float scale = 0.5f * e8m0(block.exponent);
                for (int m = 0; m < M; ++m)
                    out.values[r][m] += static_cast<float>(sums[m]) * (q[m].scale * scale);
            }
        }
    }
};

} // namespace

void scalar(const Projection& p) noexcept { run_tiles<Scalar>(p); }
} // namespace mxfp4::detail
