#include "check.hpp"
#include <spec_draft/early_stop_gate.hpp>

#include <array>
#include <limits>
#include <stdexcept>

using namespace spec_draft;

static void invalid(GateConfig cfg) {
    CHECK(!cfg.valid());
    try {
        EarlyStopGate gate(cfg);
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
}

int main() {
    GateConfig cfg;
    cfg.k_min = 0;
    invalid(cfg);
    cfg.k_min = cfg.k_max + 1;
    invalid(cfg);
    cfg.k_min = 1;
    cfg.k_max = max_draft_length + 1;
    invalid(cfg);
    cfg = {};
    cfg.policy = static_cast<Policy>(42);
    invalid(cfg);
    for (auto field : {&GateConfig::confidence_threshold, &GateConfig::cost_ratio,
                       &GateConfig::min_margin, &GateConfig::max_entropy,
                       &GateConfig::max_entropy_rise, &GateConfig::target_acceptance,
                       &GateConfig::ewma_alpha, &GateConfig::threshold_gain,
                       &GateConfig::temperature_rate}) {
        cfg = {};
        cfg.*field = std::numeric_limits<double>::quiet_NaN();
        invalid(cfg);
        cfg.*field = -0.01;
        invalid(cfg);
    }
    cfg = {};
    cfg.ewma_alpha = 0.0;
    invalid(cfg);
    cfg = {};
    cfg.cost_ratio = 1.01;
    invalid(cfg);

    for (auto policy : {Policy::confidence, Policy::expected_gain, Policy::ewma}) {
        cfg = {};
        cfg.policy = policy;
        for (cfg.k_max = 1; cfg.k_max <= 16; ++cfg.k_max) {
            for (cfg.k_min = 1; cfg.k_min <= cfg.k_max; ++cfg.k_min) {
                EarlyStopGate gate(cfg);
                for (double p : {0.1, 1.0}) {
                    const auto expected = p < 1.0 ? cfg.k_min : cfg.k_max;
                    for (std::size_t i = 1; i <= expected; ++i) {
                        const auto token = gate.step(std::array{p});
                        CHECK(token && token->length == i && gate.length() == i);
                        CHECK(token->stop() == (i == expected));
                        CHECK(gate.stopped() == token->stop());
                        if (i == cfg.k_max) {
                            CHECK(token->reason == StopReason::length_limit);
                        }
                    }
                    CHECK(!gate.step(std::array{1.0}));
                    CHECK(gate.verify(expected));
                    CHECK(gate.length() == 0 && !gate.stopped());
                }
            }
        }
    }

    cfg.k_min = cfg.k_max = max_draft_length;
    EarlyStopGate full(cfg);
    for (std::size_t i = 1; i <= max_draft_length; ++i) {
        const auto token = full.step(std::array{0.01});
        CHECK(token && token->stop() == (i == max_draft_length));
        if (token->stop()) {
            CHECK(token->survival == 0.0);
        }
    }
    CHECK(full.verify(max_draft_length));
    CHECK(full.calibration().samples == max_draft_length);
}
