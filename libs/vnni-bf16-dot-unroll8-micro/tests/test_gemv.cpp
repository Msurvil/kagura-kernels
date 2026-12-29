#include "support.hpp"

#include <algorithm>
#include <vector>

namespace test {

template<class T>
void layout() {
    constexpr std::size_t k = 137;
    for (std::size_t rows = 1; rows <= 13; ++rows) {
        std::vector<vnni::bf16> weights(rows * k);
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = vnni::bf16::from_float(static_cast<float>(i % 257) - 128);
        }
        for (std::size_t m = 1; m <= 8; ++m) {
            const vnni::shape dims{rows, k, m};
            std::vector<T> x(m * k);
            std::vector<float> y(m * rows);
            std::vector<double> ref(m * rows);
            // Each token selects two distinct columns, one with a negative sign.
            for (std::size_t t = 0; t < m; ++t) {
                x[t * k + t] = test::encode<T>(-2.0f);
                x[t * k + k - t - 1] = test::encode<T>(3.0f);
            }
            test::check(vnni::gemv_reference(dims, weights, x, ref));
            for (auto mode : test::kernels) {
                std::fill(y.begin(), y.end(), 9999.0f);
                test::check(vnni::gemv(dims, weights, x, y, mode));
                for (std::size_t t = 0; t < m; ++t) {
                    for (std::size_t r = 0; r < rows; ++r) {
                        const float expected = -2 * weights[r * k + t].to_float()
                            + 3 * weights[(r + 1) * k - t - 1].to_float();
                        test::check(ref[t * rows + r] == expected);
                        test::check(y[t * rows + r] == expected);
                    }
                }
            }
        }
    }
}

} // namespace test

int main() {
    test::layout<float>();
    test::layout<vnni::bf16>();
}
