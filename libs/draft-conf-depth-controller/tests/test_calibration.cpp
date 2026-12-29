#include "check.hpp"
#include "conf_depth/calibration.hpp"

#include <limits>

int main() {
    conf_depth::Calibrator model(0.5);
    for (int i = 0; i <= 1000; ++i) {
        const double p = i / 1000.0;
        CHECK(test::close(model.predict(p), p));
    }

    CHECK(model.observe(0.9, true));
    CHECK(test::close(model.predict(0.9), 0.95));
    CHECK(test::close(model.predict(0.875), 0.9));
    CHECK(model.observe(0.1, false));
    CHECK(test::close(model.predict(0.1), 0.05));
    CHECK(test::close(model.predict(0.9), 1.4 / 1.5));

    // An acceptance at 0.8 pools its knot with the one at 0.85.
    conf_depth::Calibrator pooled(1.0);
    CHECK(pooled.observe(0.8, true));
    CHECK(test::close(pooled.predict(0.8), 2.65 / 3.0));
    CHECK(test::close(pooled.predict(0.825), 2.65 / 3.0));
    CHECK(test::close(pooled.predict(0.85), 2.65 / 3.0));

    // Adversarial, inverted labels should never invert the fitted map.
    for (int i = 0; i < 300; ++i) {
        CHECK(pooled.observe((i % 21) / 20.0, i % 21 < 10));
    }
    double previous = 0.0;
    for (int i = 0; i <= 1000; ++i) {
        const double value = pooled.predict(i / 1000.0);
        CHECK(value >= previous && value <= 1.0);
        previous = value;
    }

    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const double before = model.predict(0.9);
    for (const double invalid : {-0.001, 1.001, nan, std::numeric_limits<double>::infinity()}) {
        CHECK(!model.observe(invalid, true));
        CHECK(model.predict(invalid) == 0.0);
        CHECK(model.predict(0.9) == before);
        CHECK(test::invalid_argument([invalid] { conf_depth::Calibrator bad(invalid); }));
    }
}
