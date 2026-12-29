#include "draft_accept/tuner.hpp"

#include <cmath>
#include <stdexcept>

namespace draft_accept {

AdaptiveWidthTuner::AdaptiveWidthTuner(const TunerConfig& config)
    : tracker_(config.tracker),
      width_(config.initial_width),
      dwell_rounds_(config.dwell_rounds),
      gain_factor_(1.0 + config.delta_pct / 100.0),
      candidate_(width_) {
    if (width_ == 0 || width_ > max_width || dwell_rounds_ == 0 ||
        !std::isfinite(config.delta_pct) || config.delta_pct < 0.0) {
        throw std::invalid_argument("invalid initial width, dwell or gain threshold");
    }
}

bool AdaptiveWidthTuner::observe(RoundTiming timing, std::span<const double> rates) noexcept {
    if (!tracker_.observe(timing, rates)) {
        return false;
    }
    decide();
    return true;
}

bool AdaptiveWidthTuner::observe_prefix(RoundTiming timing, std::size_t accepted) noexcept {
    if (!tracker_.observe_prefix(timing, accepted)) {
        return false;
    }
    decide();
    return true;
}

void AdaptiveWidthTuner::decide() noexcept {
    const auto predictions = tracker_.predict();
    std::size_t best = 1;
    for (std::size_t m = 2; m <= max_width; ++m) {
        if (predictions[m - 1].tokens_per_ms > predictions[best - 1].tokens_per_ms) {
            best = m;
        }
    }

    // Width one competes on its measured bypass cost under the same dwell rule.
    const double current = predictions[width_ - 1].tokens_per_ms;
    const double proposed = predictions[best - 1].tokens_per_ms;
    if (proposed <= current || proposed < current * gain_factor_) {
        candidate_ = width_;
        streak_ = 0;
        return;
    }
    if (candidate_ != best) {
        candidate_ = best;
        streak_ = 0;
    }
    if (++streak_ == dwell_rounds_) {
        width_ = best;
        streak_ = 0;
    }
}

}  // namespace draft_accept
