#include "check.hpp"

#include <array>
#include <type_traits>

namespace test {

template<class T>
double dot(const T* x, const T* y, std::size_t dim) {
    double sum = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(y[i]);
    }
    return sum;
}

template<class T>
void invariants(const rope::Cache& cache, rope::Layout layout) {
    constexpr bool fp64 = std::is_same_v<T, double>;
    const auto dim = cache.config().head_dim;
    const auto inputs_fp32 = test::inputs(2 * dim, 4711);
    const std::vector<T> original(inputs_fp32.begin(), inputs_fp32.end());
    const double gain = cache.amplitude();
    const auto shifted_dot = [&](std::size_t m, std::size_t n) {
        const std::array<std::size_t, 2> ids{m, n};
        const rope::Batch batch{2, 1, layout, 0, ids};
        auto x = original;
        if constexpr (fp64) {
            rope::rotate_reference(cache, batch, x, x);
        } else {
            rope::rotate_inplace(cache, batch, x);
        }
        for (std::size_t t = 0; t < 2; ++t) {
            const T* before = original.data() + t * dim;
            const T* after = x.data() + t * dim;
            const double norm = std::sqrt(test::dot(before, before, dim));
            NEAR(std::sqrt(test::dot(after, after, dim)), norm * gain, fp64 ? 1e-13 : 1e-5);
        }
        return test::dot(x.data(), x.data() + dim, dim);
    };
    const double epsilon = fp64 ? 2e-11 : 1e-5;
    const double unshifted = test::dot(original.data(), original.data() + dim, dim);
    NEAR(shifted_dot(4095, 4095), unshifted * gain * gain, epsilon);
    for (const auto delta : {1u, 14u, 799u, 2003u}) {
        NEAR(shifted_dot(4095, 4095 - delta), shifted_dot(delta, 0), epsilon);
        NEAR(shifted_dot(4095 - delta, 4095), shifted_dot(0, delta), epsilon);
    }
}

} // namespace test

int main() {
    for (const auto mode : test::modes) {
        for (const bool scaled : {false, true}) {
            if (scaled && mode != rope::Scaling::yarn) {
                continue;
            }
            const rope::Cache cache({128, 10000, 512, 4096, mode, 32, 1, scaled});
            for (auto layout : test::layouts) {
                test::invariants<float>(cache, layout);
                test::invariants<double>(cache, layout);
            }
        }
    }
}
