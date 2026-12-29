#include "test.hpp"

#include <algorithm>

int main() {
    std::array<float, 128> values{};
    for (auto method : test::methods) {
        for (auto mode : test::modes) {
            for (int bits : {2, 3, 4}) {
                test::Generator random;
                qmse::Options options;
                options.bits = bits;
                options.mode = mode;
                options.method = method;
                double original = 0.0, optimized = 0.0;
                for (int group = 0; group < 256; ++group) {
                    for (auto& value : values) value = random.laplace();
                    const auto result = qmse::optimize(values, options);
                    CHECK(result.status == qmse::Status::ok && result.converged);
                    const auto [lo, hi] = std::minmax_element(values.begin(), values.end());
                    const auto& baseline = result.baseline;
                    CHECK(baseline.ratio == 1.0);
                    if (mode == qmse::Mode::asymmetric) {
                        CHECK(baseline.quantizer.clip_lo == *lo && baseline.quantizer.clip_hi == *hi);
                    } else {
                        CHECK(baseline.quantizer.clip_hi == std::max(-*lo, *hi));
                    }
                    CHECK(result.best.mse <= baseline.mse);
                    CHECK(result.best.objective == result.best.mse);
                    original += baseline.mse;
                    optimized += result.best.mse;

                    // The warm start must preserve the best grid score, even
                    // when the quantization curve has several local minima.
                    if (group < 16) {
                        for (int i = 0; i <= 16; ++i) {
                            const auto point = qmse::evaluate(values, 0.25 + i * 0.75 / 16, options);
                            CHECK(result.best.objective <= point.point.objective);
                        }
                    }
                }
                const double reduction = 1.0 - optimized / original;
                CHECK(reduction > (bits == 4 ? 0.07 : 0.20));
                if (bits == 4 && mode == qmse::Mode::symmetric) CHECK(reduction > 0.15);
            }
        }
    }
}
