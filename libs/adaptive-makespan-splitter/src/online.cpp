// SPDX-License-Identifier: MIT
#include "makespan/online.hpp"
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace makespan {

BandwidthEstimator::BandwidthEstimator(Bandwidth priors, double alpha)
    : current_(priors), alpha_(alpha) {
    if (!(alpha > 0.0 && alpha <= 1.0) || !detail::nonnegative(priors.cpu_gbps) ||
        !detail::nonnegative(priors.pcie_gbps) || !detail::nonnegative(priors.nvme_gbps)) {
        throw std::invalid_argument("Invalid EWMA priors or weight");
    }
}

void BandwidthEstimator::observe(const Observations& samples) noexcept {
    const auto update = [this](double& rate, Sample sample) {
        if (!sample.bytes || !std::isfinite(sample.busy_us) || sample.busy_us <= 0.0) {
            return;
        }
        const double measured = static_cast<double>(sample.bytes) / 1000.0 / sample.busy_us;
        if (std::isfinite(measured) && measured > 0.0) {
            const double bounded = std::clamp(measured, rate * 0.5, rate * 2.0);
            rate = std::lerp(rate, bounded, alpha_);
        }
    };
    update(current_.cpu_gbps, samples.cpu);
    update(current_.pcie_gbps, samples.pcie);
    update(current_.nvme_gbps, samples.nvme);
}

SplitHysteresis::SplitHysteresis(double deadband) : deadband_(deadband) {
    if (!detail::nonnegative(deadband) || deadband > 1.0) {
        throw std::invalid_argument("Deadband must be in [0,1]");
    }
}

Split SplitHysteresis::choose(const Layer& layer) {
    Split choice = solve_layer_split(layer);
    if (!layer.cold() || !std::isfinite(choice.makespan_us)) {
        return choice;
    }
    if (previous_pct_ && deadband_ > 0.0) {
        const auto previous = evaluate_layer_split(layer, count_for_pct(layer.cold(), *previous_pct_));
        if (previous.makespan_us <= choice.makespan_us * (1.0 + deadband_)) {
            return previous;
        }
    }
    previous_pct_ = choice.pct;
    return choice;
}

} // namespace makespan
