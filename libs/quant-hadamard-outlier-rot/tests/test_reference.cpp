#include "test_support.hpp"

#include <bit>
#include <limits>

namespace {

template<class T>
void check_dense(qhr::Backend backend) {
    // The Sylvester matrix entry (i,j) is (-1)^popcount(i & j).
    for (std::size_t n = 1; n <= 256; n *= 2) {
        const qhr::Plan<T> plan(n, 0, std::nullopt, backend);
        const auto input = test::samples<T>(n);
        auto forward = input;
        auto inverse = input;
        plan.forward(forward);
        plan.inverse(inverse);
        test::check(forward == inverse);
        for (std::size_t i = 0; i < n; ++i) {
            double expected = 0;
            for (std::size_t j = 0; j < n; ++j) {
                expected += (std::popcount(i & j) % 2 ? -1.0 : 1.0) * input[j];
            }
            expected /= std::sqrt(static_cast<double>(n));
            test::check(std::abs(expected - forward[i]) <= 16 * std::numeric_limits<T>::epsilon());
        }
    }
}

} // namespace

int main() {
    for (auto backend : test::backends) {
        ::check_dense<float>(backend);
        ::check_dense<double>(backend);
        std::array<float, 4> values{1, 2, 3, 4};
        qhr::Plan<float>(4, 0, std::nullopt, backend).forward(values);
        test::check(values == std::array<float, 4>{5, -1, -2, 0});
    }
}
