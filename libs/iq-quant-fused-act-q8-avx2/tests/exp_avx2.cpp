// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "exp_avx2.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

void check_exp_avx2() {
    constexpr int samples = 1 << 20;
    double worst = 0.0;
    for (int i = 0; i < samples; i += 8) {
        float x[8];
        float y[8];
        for (int j = 0; j < 8; ++j) {
            x[j] = -104.0f * static_cast<float>(i + j) / samples;
        }
        _mm256_storeu_ps(y, iq_quant::detail::exp_negative(_mm256_loadu_ps(x)));
        for (int j = 0; j < 8; ++j) {
            const double ref = std::exp(static_cast<double>(x[j]));
            CHECK(std::isfinite(y[j]) && y[j] >= 0.0f);
            if (ref < std::numeric_limits<float>::min()) {
                // At the underflow boundary the real result may be below one FP32 ulp.
                CHECK(std::abs(y[j] - ref) <= std::numeric_limits<float>::denorm_min());
            } else {
                worst = std::max(worst, std::abs(y[j] - ref) / ref);
            }
        }
    }
    float tail[8];
    _mm256_storeu_ps(tail, iq_quant::detail::exp_negative(
        _mm256_set1_ps(-std::numeric_limits<float>::max())));
    for (float v : tail) {
        CHECK(v == 0.0f);
    }
    std::printf("exp samples=%d max relative error=%.9g (normal FP32)\n", samples, worst);
    CHECK(worst < 1.0e-4);
}
