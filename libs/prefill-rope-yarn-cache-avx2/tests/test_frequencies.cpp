#include "check.hpp"

#include <algorithm>
#include <numbers>

int main() {
    rope::Config config{16, 10000.0, 2048, 8192};
    for (auto mode : test::modes) {
        config.scaling = mode;
        const rope::Cache cache(config);
        CHECK(cache.scale() == 4.0);
        NEAR(cache.mscale(), mode == rope::Scaling::yarn ? 1.138629436111989 : 1.0, 1e-15);
        CHECK(cache.frequencies().size() == 8);
        // For this context, 32 and 1 turns cross at pairs 2.02 and 5.03.
        // The outward-rounded endpoints are 2 and 6.
        constexpr double yarn[] = {1, 1, 1, 0.8125, 0.625, 0.4375, 0.25, 0.25};
        for (std::size_t i = 0; i < 8; ++i) {
            const double exponent = static_cast<double>(i) / 8.0;
            const double base = 1.0 / std::pow(10000.0, exponent);
            double expected = base;
            if (mode == rope::Scaling::linear) {
                expected = base / 4.0;
            } else if (mode == rope::Scaling::ntk_aware) {
                const auto theta = 10000.0 * std::pow(4.0, 16.0 / 14.0);
                expected = 1.0 / std::pow(theta, exponent);
            } else if (mode == rope::Scaling::ntk_by_parts) {
                const auto wavelength = 2.0 * std::numbers::pi / base;
                const auto blend = std::clamp((2048.0 / wavelength - 1.0) / 31.0, 0.0, 1.0);
                expected *= 0.25 + 0.75 * blend;
            } else if (mode == rope::Scaling::yarn) {
                expected *= yarn[i];
            }
            NEAR(cache.frequencies()[i], expected, 1e-14 * base);
        }
    }

    const rope::Cache custom({16, 10000, 512, 1024, rope::Scaling::yarn, 16.0, 2.0});
    // Here the endpoints are 1 and 4.
    NEAR(custom.frequencies()[2], 0.1 * (5.0 / 6.0), 1e-15);
    NEAR(custom.frequencies()[4], 0.005, 1e-15);
    const rope::Cache tiny({2, 3000, 1, 3, rope::Scaling::ntk_aware});
    CHECK(tiny.frequencies()[0] == 1.0);

    for (auto mode : test::modes) {
        const rope::Cache shorter({6, 625, 1000, 500, mode});
        CHECK(shorter.scale() == 1.0);
        NEAR(shorter.frequencies()[1], 1.0 / std::cbrt(625.0), 1e-15);
    }
}
