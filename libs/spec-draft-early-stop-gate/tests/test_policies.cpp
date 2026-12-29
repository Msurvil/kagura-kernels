#include "check.hpp"
#include <spec_draft/early_stop_gate.hpp>

#include <array>
#include <limits>

using namespace spec_draft;

int main() {
    GateConfig cfg;
    cfg.policy = Policy::confidence;
    cfg.confidence_threshold = 0.75;
    EarlyStopGate fixed(cfg);
    auto token = fixed.step(std::array{0.75, 0.25});
    CHECK(token && !token->stop() && token->length == 1);
    token = fixed.step(std::array{0.74, 0.26});
    CHECK(token && token->reason == StopReason::confidence);
    CHECK(near(token->survival, 0.75 * 0.74));
    CHECK(fixed.verify(0));
    CHECK(fixed.threshold() == 0.75);
    token = fixed.step(std::array{0.75});
    CHECK(token && token->calibrated_confidence < 0.75 && !token->stop());

    cfg.policy = Policy::expected_gain;
    cfg.cost_ratio = 0.375;
    EarlyStopGate expected(cfg);
    token = expected.step(std::array{0.75});
    CHECK(token && token->survival == 0.75 && !token->stop());
    token = expected.step(std::array{0.5});
    CHECK(token && token->survival == cfg.cost_ratio && !token->stop());
    token = expected.step(std::array{0.875});
    CHECK(token && token->survival == 0.328125 && token->reason == StopReason::cost);

    cfg.policy = Policy::ewma;
    cfg.ewma_alpha = 0.5;
    cfg.target_acceptance = 0.75;
    cfg.threshold_gain = 0.5;
    cfg.temperature_rate = 0.0;
    EarlyStopGate online(cfg);
    token = online.step(std::array{0.7});
    CHECK(token && token->reason == StopReason::confidence);
    CHECK(online.verify(0));
    CHECK(near(online.acceptance_ewma(), 0.375));
    CHECK(near(online.threshold(), 0.9375));
    token = online.step(std::array{0.8});
    CHECK(token && token->stop());
    CHECK(online.verify(1));
    CHECK(near(online.threshold(), 0.78125));
    token = online.step(std::array{0.8});
    CHECK(token && !token->stop());

    const std::array flat{0.25, 0.25, 0.25, 0.25};
    for (auto policy : {Policy::confidence, Policy::expected_gain, Policy::ewma}) {
        cfg = GateConfig{};
        cfg.policy = policy;
        cfg.confidence_threshold = cfg.cost_ratio = 0.0;
        EarlyStopGate rise(cfg);
        CHECK(rise.step(std::array{1.0}).has_value());
        token = rise.step(flat);
        CHECK(token && token->reason == StopReason::entropy_rise);

        cfg.max_entropy = 1.0;
        EarlyStopGate absolute(cfg);
        token = absolute.step(flat);
        CHECK(token && token->reason == StopReason::entropy);

        cfg.max_entropy = std::numeric_limits<double>::infinity();
        cfg.min_margin = 0.25;
        EarlyStopGate margin(cfg);
        token = margin.step(std::array{0.5, 0.25});
        CHECK(token && !token->stop());
        token = margin.step(std::array{0.5, 0.5});
        CHECK(token && token->reason == StopReason::margin);
    }
}
