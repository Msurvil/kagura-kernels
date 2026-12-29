#include "check.hpp"
#include "conf_depth/controller.hpp"

#include <array>

int main() {
    conf_depth::Config config;
    config.decay = 0.96;
    conf_depth::Controller controller(config);
    const std::array top{0.6, 0.2};
    const auto cold = controller.step(top);
    CHECK(cold && test::close(cold->alpha, 0.6));
    CHECK(!cold->stop());

    // Repeated observations at the same confidence change the decision.
    for (int i = 0; i < 150; ++i) {
        CHECK(controller.observe(cold->features.confidence, false));
    }
    controller.reset();
    const auto low = controller.step(top);
    CHECK(low && low->depth == 1 && low->alpha < 0.2);
    CHECK(low->stop());
    CHECK(low->survival == low->alpha);

    for (int i = 0; i < 150; ++i) {
        CHECK(controller.observe(cold->features.confidence, true));
    }
    controller.reset();
    const auto high = controller.step(top);
    CHECK(high && high->alpha > 0.9);
    CHECK(!high->stop());
    CHECK(high->alpha == controller.calibration().predict(0.6));
    CHECK(test::close(high->expected_committed, 1.0 + high->alpha));

    // Decay zero retains just the last sample, even across different bins.
    conf_depth::Calibrator latest(0.0);
    CHECK(latest.observe(0.9, true));
    CHECK(latest.observe(0.1, false));
    CHECK(test::close(latest.predict(0.9), 0.9));
    CHECK(test::close(latest.predict(0.1), 0.05));

    // Both endpoint bins can learn from errors.
    CHECK(latest.observe(1.0, false));
    CHECK(latest.predict(1.0) < 1.0);
    CHECK(latest.observe(0.0, true));
    CHECK(latest.predict(0.0) > 0.0);
}
