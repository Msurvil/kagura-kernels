#include "conf_depth/controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace conf_depth {

Controller::Controller(Config config) : config_(config), calibration_(config.decay) {
    config_.k_max = std::clamp(config.k_max, 1, depth_limit);
    config_.k_min = std::clamp(config.k_min, 1, config_.k_max);
    if (!(config.tau_stop >= 0.0 && config.tau_stop <= 1.0)) {
        throw std::invalid_argument("tau_stop must be in [0, 1]");
    }
    if (!(config.draft_ms >= 0.0 && std::isfinite(config.draft_ms))) {
        throw std::invalid_argument("draft cost must be finite and nonnegative");
    }
    for (int t = 1; t <= config_.k_max; ++t) {
        const auto i = static_cast<std::size_t>(t - 1);
        const double verify = config.verify_ms[i];
        const double cost = t * config.draft_ms + verify;
        // Even an all-accepted block must have a representable utility.
        if (!(verify >= 0.0 && std::isfinite(cost) &&
              cost > (depth_limit + 1.0) / std::numeric_limits<double>::max())) {
            throw std::invalid_argument("invalid verification cost or total block time");
        }
        costs_[i] = cost;
    }
}

void Controller::reset() noexcept {
    depth_ = 0;
    survival_ = 1.0;
    expected_ = 1.0;
    finished_ = false;
}

std::optional<Decision> Controller::step(
    std::span<const float> top, std::optional<double> next_confidence) noexcept {
    return advance(extract_features(top), next_confidence);
}

std::optional<Decision> Controller::step(
    std::span<const double> top, std::optional<double> next_confidence) noexcept {
    return advance(extract_features(top), next_confidence);
}

std::optional<Decision> Controller::advance(
    std::optional<Features> features, std::optional<double> next_confidence) noexcept {
    if (finished_ || !features ||
        (next_confidence && !(*next_confidence >= 0.0 && *next_confidence <= 1.0))) {
        return std::nullopt;
    }

    const double alpha = calibration_.predict(features->confidence);
    survival_ *= alpha;
    // Verification contributes one correction or bonus token, plus the
    // accepted prefix. The probability that its length reaches t is S_t.
    expected_ += survival_;
    const double utility = expected_ / costs_[static_cast<std::size_t>(depth_)];
    ++depth_;

    std::optional<double> next_utility;
    StopReason reason = StopReason::none;
    if (depth_ == config_.k_max) {
        reason = StopReason::max_depth;
    } else {
        const double forecast = next_confidence ? calibration_.predict(*next_confidence) : alpha;
        next_utility = (expected_ + survival_ * forecast) / costs_[static_cast<std::size_t>(depth_)];
        if (depth_ >= config_.k_min) {
            if (survival_ < config_.tau_stop) {
                reason = StopReason::low_survival;
            } else if (*next_utility < utility) {
                reason = StopReason::marginal_loss;
            }
        }
    }
    finished_ = reason != StopReason::none;
    return Decision{depth_, *features, alpha, survival_, expected_, utility, next_utility, reason};
}

}  // namespace conf_depth
