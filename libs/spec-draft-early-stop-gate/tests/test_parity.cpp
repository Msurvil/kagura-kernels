#include "check.hpp"
#include <spec_draft/early_stop_gate.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <numbers>
#include <random>

using namespace spec_draft;

int main() {
    std::mt19937 rng(2847);
    for (auto policy : {Policy::confidence, Policy::expected_gain, Policy::ewma}) {
        GateConfig cfg;
        cfg.policy = policy;
        cfg.k_min = 2;
        cfg.k_max = 8;
        cfg.cost_ratio = 0.2631;
        cfg.confidence_threshold = 0.5713;
        cfg.max_entropy_rise = 0.41;
        EarlyStopGate floats(cfg), doubles(cfg);
        long double rate = cfg.target_acceptance;
        long double beta = 1;
        for (int round = 0; round < 2000; ++round) {
            long double survival = 1;
            long double previous = 0;
            long double gradient = 0;
            const std::size_t first_failure = rng() % (cfg.k_max + 1);
            for (std::size_t t = 1; t <= cfg.k_max; ++t) {
                std::array<float, 8> input{};
                int mass = static_cast<int>(rng() % 8);
                for (auto& v : input) {
                    v = static_cast<float>(1 + rng() % 6);
                    mass += static_cast<int>(v);
                }
                const int boost = static_cast<int>(rng() % 100);
                input[rng() % input.size()] += static_cast<float>(boost);
                mass += boost;
                for (auto& v : input) {
                    v /= static_cast<float>(mass);
                }
                std::array<double, 8> sorted{};
                std::copy(input.begin(), input.end(), sorted.begin());
                const auto a = floats.step(input);
                const auto b = doubles.step(sorted);
                CHECK(a && b && a->reason == b->reason && a->length == t && b->length == t);
                CHECK(a->survival == b->survival && a->calibrated_confidence == b->calibrated_confidence);
                CHECK(a->uncertainty.entropy == b->uncertainty.entropy);

                const auto top = std::max_element(sorted.begin(), sorted.end());
                CHECK(a->uncertainty.top_index == static_cast<std::size_t>(top - sorted.begin()));
                std::sort(sorted.begin(), sorted.end(), std::greater<>{});
                const long double p = sorted[0];
                long double entropy = 0;
                for (long double v : sorted) {
                    entropy -= v * std::log2(v) * std::numbers::ln2_v<long double>;
                }
                survival *= p;
                const long double pos = std::pow(p, beta);
                const long double q = pos / (pos + std::pow(1 - p, beta));
                CHECK(a->uncertainty.p_max == p && a->uncertainty.margin == sorted[0] - sorted[1]);
                CHECK(near(a->uncertainty.entropy, static_cast<double>(entropy)));
                CHECK(near(a->survival, static_cast<double>(survival)));
                CHECK(near(a->calibrated_confidence, static_cast<double>(q)));

                const long double threshold = std::clamp(cfg.confidence_threshold
                    + cfg.threshold_gain * (cfg.target_acceptance - rate), 0.0L, 1.0L);
                StopReason reason = StopReason::none;
                if (t == cfg.k_max) {
                    reason = StopReason::length_limit;
                } else if (t >= cfg.k_min) {
                    if (entropy - previous > cfg.max_entropy_rise) {
                        reason = StopReason::entropy_rise;
                    } else if (policy == Policy::expected_gain && survival < cfg.cost_ratio) {
                        reason = StopReason::cost;
                    } else if ((policy == Policy::confidence && p < cfg.confidence_threshold)
                               || (policy == Policy::ewma && q < threshold)) {
                        reason = StopReason::confidence;
                    }
                }
                CHECK(a->reason == reason);
                previous = entropy;

                if (t <= first_failure + 1) {
                    const long double y = t <= first_failure ? 1 : 0;
                    gradient += (q - y) * (std::log(p) - std::log1p(-p));
                }
                if (reason != StopReason::none) {
                    const auto accepted = std::min(t, first_failure);
                    const auto observed = std::min(t, accepted + 1);
                    for (std::size_t i = 0; i < observed; ++i) {
                        rate = (1.0L - cfg.ewma_alpha) * rate + (i < accepted ? cfg.ewma_alpha : 0.0);
                    }
                    beta = std::clamp(beta - cfg.temperature_rate * gradient / cfg.k_max, 0.25L, 4.0L);
                    CHECK(floats.verify(accepted) && doubles.verify(accepted));
                    CHECK(near(floats.acceptance_ewma(), static_cast<double>(rate)));
                    CHECK(near(floats.calibration().temperature, static_cast<double>(1 / beta)));
                    CHECK(floats.calibration().scaled_ece == doubles.calibration().scaled_ece);
                    break;
                }
            }
        }
    }
}
