#include "check.hpp"
#include <spec_draft/early_stop_gate.hpp>

#include <array>
#include <limits>

using namespace spec_draft;

static double sample(EarlyStopGate& gate, double p, bool accepted) {
    const auto token = gate.step(std::array{p});
    CHECK(token && token->stop());
    CHECK(gate.verify(accepted ? 1 : 0));
    return token->calibrated_confidence;
}

int main() {
    GateConfig cfg;
    cfg.k_max = 1;
    cfg.temperature_rate = 0.0;
    EarlyStopGate bins(cfg);
    CHECK(bins.calibration().raw_ece == 0.0 && bins.calibration().temperature == 1.0);
    sample(bins, 0.80, true);
    sample(bins, 0.85, false);
    sample(bins, 1.00, false);
    sample(bins, 0.50, true);
    CHECK(near(bins.calibration().raw_ece, (0.65 + 1.0 + 0.5) / 4.0));
    CHECK(bins.calibration().scaled_ece == bins.calibration().raw_ece);

    cfg.temperature_rate = 0.05;
    EarlyStopGate over(cfg), under(cfg);
    CHECK(sample(over, 0.8, false) == 0.8);
    CHECK(over.calibration().temperature > 1.0);
    CHECK(sample(over, 0.8, true) < 0.8);
    CHECK(sample(under, 0.7, true) == 0.7);
    CHECK(under.calibration().temperature < 1.0);
    CHECK(sample(under, 0.7, false) > 0.7);
    for (int i = 0; i < 12000; ++i) {
        sample(over, 0.8, i % 3 != 0);
        sample(under, 0.7, i % 8 != 0);
    }
    for (auto stats : {over.calibration(), under.calibration()}) {
        CHECK(stats.samples == 12002 && stats.temperature >= 0.25 && stats.temperature <= 4.0);
        CHECK(stats.raw_ece > 0.13 && stats.scaled_ece < 0.02);
    }

    cfg.temperature_rate = 1.0;
    cfg.threshold_gain = 10.0;
    cfg.ewma_alpha = 1.0;
    EarlyStopGate extremes(cfg);
    for (int i = 0; i < 100; ++i) {
        sample(extremes, 0.9, false);
    }
    CHECK(extremes.calibration().temperature == 4.0 && extremes.threshold() == 1.0);
    CHECK(sample(extremes, 1.0, true) == 1.0 && extremes.threshold() == 0.0);
    for (int i = 0; i < 256; ++i) {
        sample(extremes, 0.8, true);
        if (i == 99) {
            CHECK(near(extremes.calibration().temperature, 0.2633905016849281));
        }
    }
    CHECK(extremes.calibration().temperature == 0.25);
    CHECK(sample(extremes, 0.5, true) == 0.5);
    CHECK(std::isfinite(sample(extremes, std::numeric_limits<double>::denorm_min(), true)));
}
