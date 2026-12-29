#include "test_support.hpp"

#include <algorithm>
#include <bit>
#include <numeric>

namespace {

template<class T>
void check_orthogonality() {
    constexpr bool fp32 = std::is_same_v<T, float>;
    double worst_error = 0;
    double worst_norm = 0;
    for (auto backend : test::backends) {
        for (std::size_t n : {1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2304, 4096, 5120}) {
            const auto block = std::has_single_bit(n) ? n : 128;
            for (bool randomized : {false, true}) {
                const auto seed = randomized ? std::optional<std::uint64_t>{42} : std::nullopt;
                const qhr::Plan<T> plan(n, block, seed, backend);
                const auto original = test::samples<T>(n);
                const double length = test::norm(original);
                for (bool reverse : {false, true}) {
                    auto row = original;
                    reverse ? plan.inverse(row) : plan.forward(row);
                    const double drift = std::abs(test::norm(row) / length - 1);
                    reverse ? plan.forward(row) : plan.inverse(row);
                    const double error = test::distance(row, original);
                    test::check(drift <= (fp32 ? 2e-7 : 2e-14));
                    test::check(error <= (fp32 ? 1e-5 : 1e-13));
                    worst_error = std::max(worst_error, error);
                    worst_norm = std::max(worst_norm, drift);
                }
            }
        }
        // Powers of four have an exactly representable binary scale.
        for (std::size_t n : {4, 16, 64, 256, 1024, 4096}) {
            const qhr::Plan<T> plan(n, n, 57, backend);
            std::vector<T> row(n);
            for (std::size_t i = 0; i < n; ++i) {
                row[i] = static_cast<T>(static_cast<int>(i % 7) - 3);
            }
            row[n / 2] = T{100};
            std::vector<T> weights(n);
            weights[n / 2] = T{1};
            const auto original = row;
            plan.forward(row);
            plan.forward(weights);
            test::check(test::norm(row) == test::norm(original));
            test::check(test::norm(weights) == 1.0);
            test::check(std::inner_product(row.begin(), row.end(), weights.begin(), 0.0) == 100.0);
            plan.inverse(row);
            test::check(row == original);
        }
    }
    std::printf("FP%u max L2 error %.6g, max relative norm drift %.6g\n",
                fp32 ? 32u : 64u, worst_error, worst_norm);
}

} // namespace

int main() {
    ::check_orthogonality<float>();
    ::check_orthogonality<double>();
}
