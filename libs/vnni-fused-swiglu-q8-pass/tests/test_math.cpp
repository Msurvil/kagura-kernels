#include "check.hpp"
#include "vector_math.hpp"

#include <numbers>

int main() {
    namespace vec = swiglu_q8::detail;
    double exp_error = 0.0;
    double silu_error = 0.0;
    // Include exact and neighboring range-reduction boundaries.
    for (int k = -1000; k <= 1000; ++k) {
        const double mid = (k + 0.5) * std::numbers::ln2;
        double input[] = {std::nextafter(mid, -1000.0), mid, std::nextafter(mid, 1000.0),
                          k * std::numbers::ln2};
        double output[4];
        _mm256_storeu_pd(output, vec::fast_exp(_mm256_loadu_pd(input)));
        for (int j = 0; j < 4; ++j) {
            exp_error = std::max(exp_error, std::abs(output[j] / std::exp(input[j]) - 1.0));
            test::require(std::isfinite(output[j]));
        }
    }

    for (int i = -208 * 2048; i < 208 * 2048; i += 4) {
        double input[4], outputs[4], exps[4];
        for (int j = 0; j < 4; ++j) {
            input[j] = (i + j) / 2048.0;
        }
        const auto x = _mm256_loadu_pd(input);
        _mm256_storeu_pd(outputs, vec::silu(x));
        _mm256_storeu_pd(exps, vec::fast_exp(x));
        for (int j = 0; j < 4; ++j) {
            const double ref = input[j] / (1.0 + std::exp(-input[j]));
            test::require(std::isfinite(exps[j]) && std::isfinite(outputs[j]));
            exp_error = std::max(exp_error, std::abs(exps[j] / std::exp(input[j]) - 1.0));
            if (ref == 0.0) {
                test::require(outputs[j] == 0.0);
            } else {
                silu_error = std::max(silu_error, std::abs(outputs[j] / ref - 1.0));
            }
        }
    }
    std::printf("maximum relative error exp %.3g, SiLU %.3g\n", exp_error, silu_error);
    test::require(exp_error <= 1e-5 && silu_error <= 1e-5);
}
