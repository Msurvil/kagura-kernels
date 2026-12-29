#include "test_support.hpp"
#include "../bench/outlier_data.hpp"

#include <bit>

int main() {
    for (std::size_t n : {64, 128, 256, 1024, 2304, 4096, 5120}) {
        const auto block = std::has_single_bit(n) ? n : 128;
        const auto original = outliers::make_row(n);
        const auto before = outliers::measure(original);
        const double expected_crest = 100 / std::sqrt((9999.0 + n) / n);
        test::check(std::abs(before.crest - expected_crest) < 1e-12);
        for (auto backend : test::backends) {
            const qhr::Plan<float> plan(n, block, outliers::rotation_seed, backend);
            auto row = original;
            plan.forward(row);
            const auto after = outliers::measure(row);
            test::check(before.crest > 5 * after.crest);
            test::check(before.kurtosis > 25 * after.kurtosis);
            test::check(std::abs(test::norm(row) / test::norm(original) - 1) < 2e-7);
            plan.inverse(row);
            const double error = test::distance(row, original);
            if (backend == qhr::Backend::automatic) {
                std::printf("%zu crest %.3f -> %.3f, kurtosis %.3f -> %.3f, L2 %.6g\n",
                            n, before.crest, after.crest, before.kurtosis, after.kurtosis, error);
            }
            test::check(error <= 1e-5);
        }
    }
}
