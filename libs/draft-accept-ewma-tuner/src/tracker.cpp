#include "draft_accept/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace draft_accept {
namespace {

// Leave room for the sum of all costs and for the maximum token count / cost.
constexpr double max_ms = std::numeric_limits<double>::max() / (2 * max_width);
constexpr double min_verify_ms = std::numeric_limits<double>::min() * max_width;

bool valid_alpha(double value) noexcept {
    return value >= 0.0 && value <= 1.0;
}

bool valid_draft(double ms) noexcept {
    return ms >= 0.0 && ms <= max_ms;
}

bool valid_verify(double ms) noexcept {
    return ms >= min_verify_ms && ms <= max_ms;
}

double gain(double tau) noexcept {
    // For very short time constants the gain rounds to one.
    return tau < 0.001 ? 1.0 : -std::expm1(-1.0 / tau);
}

double acceptance(DualEwma alpha) noexcept {
    // Average nearby estimates. As they diverge, reduce the pull of the old regime.
    constexpr double agreement_band = 0.025;
    const double gap = alpha.slow - alpha.fast;
    const double scaled = gap / agreement_band;
    return alpha.fast + 0.5 * gap / (1.0 + scaled * scaled);
}

}  // namespace

EwmaTracker::EwmaTracker(const TrackerConfig& config) {
    if (!(config.tau_fast > 0.0 && config.tau_fast < config.tau_slow &&
          std::isfinite(config.tau_slow))) {
        throw std::invalid_argument("expected finite 0 < tau_fast < tau_slow");
    }
    if (!valid_alpha(config.initial_alpha) || !valid_draft(config.draft_ms_per_token) ||
        !std::all_of(config.verify_ms.begin(), config.verify_ms.end(), valid_verify)) {
        throw std::invalid_argument("invalid acceptance or timing prior");
    }

    gain_ = {gain(config.tau_fast), gain(config.tau_slow)};
    draft_ = {config.draft_ms_per_token, config.draft_ms_per_token};
    alpha_.fill({config.initial_alpha, config.initial_alpha});
    for (std::size_t i = 0; i < max_width; ++i) {
        verify_ms_[i] = {config.verify_ms[i], config.verify_ms[i]};
    }
}

void EwmaTracker::update(DualEwma& state, double sample) const noexcept {
    state.fast = std::lerp(state.fast, sample, gain_.fast);
    state.slow = std::lerp(state.slow, sample, gain_.slow);
}

bool EwmaTracker::observe(RoundTiming timing, std::span<const double> rates) noexcept {
    if (timing.width == 0 || timing.width > max_width || !valid_draft(timing.draft_ms) ||
        !valid_verify(timing.verify_ms) || (timing.width == 1 && timing.draft_ms != 0.0) ||
        rates.size() > max_positions || !std::all_of(rates.begin(), rates.end(), valid_alpha)) {
        return false;
    }

    if (timing.width > 1) {
        update(draft_, timing.draft_ms / static_cast<double>(timing.width - 1));
    }
    update(verify_ms_[timing.width - 1], timing.verify_ms);
    for (std::size_t i = 0; i < rates.size(); ++i) {
        update(alpha_[i], rates[i]);
    }
    return true;
}

bool EwmaTracker::observe_prefix(RoundTiming timing, std::size_t accepted) noexcept {
    if (timing.width > max_width || accepted >= timing.width) {
        return false;
    }
    AcceptanceProfile samples{};
    std::fill_n(samples.begin(), accepted, 1.0);
    const auto seen = std::min(accepted + 1, timing.width - 1);
    return observe(timing, std::span<const double>(samples.data(), seen));
}

Predictions EwmaTracker::predict() const noexcept {
    const double draft = std::midpoint(draft_.fast, draft_.slow);
    double survival = 1.0;
    double accepted = 0.0;
    Predictions result{};
    for (std::size_t i = 0; i < max_width; ++i) {
        if (i != 0) {
            survival *= acceptance(alpha_[i - 1]);
            accepted += survival;
        }
        const auto verify = verify_ms_[i];
        const double time = std::midpoint(verify.fast, verify.slow) + static_cast<double>(i) * draft;
        result[i] = {accepted, time, (1.0 + accepted) / time};
    }
    return result;
}

}  // namespace draft_accept
