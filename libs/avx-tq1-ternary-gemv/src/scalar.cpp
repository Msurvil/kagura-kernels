// SPDX-License-Identifier: MIT
#include "kernel.hpp"

namespace tq1::detail {
namespace {
struct Scalar {
    using Decoded = std::array<std::int8_t, block_size>;

    static Decoded decode(const BlockTQ1& block) noexcept {
        Decoded t;
        unpack_tq1(block, t.data());
        return t;
    }

    static int dot(const Decoded& w, const std::int8_t* x) noexcept {
        int sum = 0;
        for (std::size_t i = 0; i < block_size; ++i) {
            // Select in int precision so subtracting -128 stays exact.
            const int a = x[i];
            sum += (a & -(w[i] > 0)) - (a & -(w[i] < 0));
        }
        return sum;
    }
};
}  // namespace

void scalar(const BlockTQ1* w, const BlockQ8* x, float* y, std::size_t m,
            std::size_t n, std::size_t blocks) noexcept {
    run<Scalar>(w, x, y, m, n, blocks);
}
}  // namespace tq1::detail
