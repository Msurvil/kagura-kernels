#include "check.hpp"
#include <spec_draft/early_stop_gate.hpp>

#include <array>

using namespace spec_draft;

int main() {
    GateConfig cfg;
    cfg.k_min = cfg.k_max = 4;
    cfg.ewma_alpha = 0.5;
    cfg.target_acceptance = 0.5;
    EarlyStopGate gate(cfg);
    const std::array probabilities{0.75, 0.25};
    CHECK(!gate.verify(0));
    CHECK(!gate.step(std::array{0.8, 0.7}));
    CHECK(gate.length() == 0);
    CHECK(gate.step(probabilities).has_value());
    CHECK(!gate.verify(1));
    CHECK(!gate.step(std::span<const double>{}));
    CHECK(gate.length() == 1);
    auto token = gate.step(probabilities);
    CHECK(token && token->survival == 0.5625);
    CHECK(gate.step(probabilities).has_value());
    CHECK(gate.step(probabilities).has_value());
    CHECK(!gate.verify(5));
    CHECK(gate.stopped() && gate.length() == 4 && gate.calibration().samples == 0);
    CHECK(gate.verify(1));
    CHECK(!gate.verify(1));
    CHECK(gate.calibration().samples == 2);
    CHECK(near(gate.calibration().raw_ece, 0.25));
    CHECK(near(gate.acceptance_ewma(), 0.375));

    const double temperature = gate.calibration().temperature;
    const double expected_beta = 1.0 - cfg.temperature_rate * 0.5 * std::log(3.0) / 4.0;
    CHECK(near(temperature, 1.0 / expected_beta));
    token = gate.step(probabilities);
    CHECK(token && token->survival == 0.75);
    gate.discard();
    CHECK(!gate.stopped() && gate.length() == 0);
    CHECK(gate.calibration().samples == 2 && gate.calibration().temperature == temperature);
    for (int i = 0; i < 4; ++i) {
        CHECK(gate.step(probabilities).has_value());
    }
    CHECK(gate.verify(4));
    CHECK(gate.calibration().samples == 6);
    CHECK(near(gate.calibration().raw_ece, 0.5 / 6.0));
    CHECK(near(gate.acceptance_ewma(), 0.9609375));
}
