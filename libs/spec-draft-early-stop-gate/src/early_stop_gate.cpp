#include "spec_draft/early_stop_gate.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace spec_draft {
namespace {

bool unit_interval(double x) noexcept {
    return x >= 0.0 && x <= 1.0;
}

double log_odds(double p) noexcept {
    return std::log(p / (1.0 - p));
}

double scale(double p, double inverse_temperature) noexcept {
    if (inverse_temperature == 1.0 || p == 1.0) {
        return p;
    }
    const double x = inverse_temperature * log_odds(p);
    const double e = std::exp(-std::abs(x));
    return x >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

} // namespace

bool GateConfig::valid() const noexcept {
    return (policy == Policy::confidence || policy == Policy::expected_gain || policy == Policy::ewma)
        && k_min >= 1 && k_min <= k_max && k_max <= max_draft_length
        && unit_interval(confidence_threshold) && unit_interval(cost_ratio)
        && unit_interval(min_margin) && max_entropy >= 0.0 && max_entropy_rise >= 0.0
        && unit_interval(target_acceptance) && unit_interval(ewma_alpha) && ewma_alpha > 0.0
        && threshold_gain >= 0.0 && std::isfinite(threshold_gain)
        && unit_interval(temperature_rate);
}

EarlyStopGate::EarlyStopGate(GateConfig config)
    : config_(config), acceptance_(config.target_acceptance) {
    if (!config_.valid()) {
        throw std::invalid_argument("Invalid speculative draft gate configuration");
    }
}

double EarlyStopGate::threshold() const noexcept {
    if (config_.policy != Policy::ewma) {
        return config_.confidence_threshold;
    }
    const double correction = config_.threshold_gain * (config_.target_acceptance - acceptance_);
    return std::clamp(config_.confidence_threshold + correction, 0.0, 1.0);
}

std::optional<Step> EarlyStopGate::step(std::span<const double> top_m) noexcept {
    if (!stopped_) {
        if (auto u = estimate(top_m)) {
            return advance(*u);
        }
    }
    return std::nullopt;
}

std::optional<Step> EarlyStopGate::step(std::span<const float> top_m) noexcept {
    if (!stopped_) {
        if (auto u = estimate(top_m)) {
            return advance(*u);
        }
    }
    return std::nullopt;
}

Step EarlyStopGate::advance(Uncertainty u) noexcept {
    const double scaled = scale(u.p_max, inverse_temperature_);
    predictions_[length_++] = {u.p_max, scaled};
    survival_ *= u.p_max;
    const StopReason reason = decide(u, scaled);
    previous_entropy_ = u.entropy;
    stopped_ = reason != StopReason::none;
    return {length_, u, survival_, scaled, reason};
}

StopReason EarlyStopGate::decide(const Uncertainty& u, double scaled) const noexcept {
    if (length_ == config_.k_max) {
        return StopReason::length_limit;
    }
    if (length_ < config_.k_min) {
        return StopReason::none;
    }
    if (u.entropy > config_.max_entropy) {
        return StopReason::entropy;
    }
    if (length_ > 1 && u.entropy - previous_entropy_ > config_.max_entropy_rise) {
        return StopReason::entropy_rise;
    }
    if (u.margin < config_.min_margin) {
        return StopReason::margin;
    }
    if (config_.policy == Policy::expected_gain) {
        // E[accepted through t] - E[accepted through t-1] = P(all t accepted).
        return survival_ < config_.cost_ratio ? StopReason::cost : StopReason::none;
    }
    const double confidence = config_.policy == Policy::ewma ? scaled : u.p_max;
    return confidence < threshold() ? StopReason::confidence : StopReason::none;
}

void EarlyStopGate::record(Histogram& bins, double confidence, double label) noexcept {
    const auto index = static_cast<std::size_t>(confidence * static_cast<double>(bins.size()));
    bins[std::min(index, bins.size() - 1)] += confidence - label;
}

bool EarlyStopGate::verify(std::size_t accepted_prefix) noexcept {
    if (!stopped_ || accepted_prefix > length_) {
        return false;
    }

    // Only the first failure is observed. Later draft positions are censored.
    const auto observed = std::min(length_, accepted_prefix + 1);
    double gradient = 0.0;
    for (std::size_t i = 0; i < observed; ++i) {
        const auto [raw, scaled] = predictions_[i];
        const double label = i < accepted_prefix ? 1.0 : 0.0;
        record(raw_, raw, label);
        record(scaled_, scaled, label);
        acceptance_ += config_.ewma_alpha * (label - acceptance_);
        // Binary cross-entropy derivative with respect to inverse temperature.
        // Exact certainty is invariant under finite temperature scaling.
        if (raw < 1.0) {
            gradient += (scaled - label) * log_odds(raw);
        }
    }
    samples_ += observed;
    // Use a fixed denominator. Dividing by the observed length would give an
    // early rejection more influence than a label in a fully accepted draft.
    const double delta = config_.temperature_rate * gradient / static_cast<double>(config_.k_max);
    inverse_temperature_ = std::clamp(inverse_temperature_ - delta, 0.25, 4.0);
    discard();
    return true;
}

void EarlyStopGate::discard() noexcept {
    length_ = 0;
    stopped_ = false;
    survival_ = 1.0;
    previous_entropy_ = 0.0;
}

double EarlyStopGate::ece(const Histogram& bins) const noexcept {
    if (samples_ == 0) {
        return 0.0;
    }
    // Each bin's absolute residual already includes its population weight.
    double total = 0.0;
    for (double residual : bins) {
        total += std::abs(residual);
    }
    return total / static_cast<double>(samples_);
}

Calibration EarlyStopGate::calibration() const noexcept {
    return {samples_, ece(raw_), ece(scaled_), 1.0 / inverse_temperature_};
}

} // namespace spec_draft
