#include "draft_kl/guard.hpp"

#include <cmath>
#include <stdexcept>

namespace draft_kl {

DriftGuard::DriftGuard(GuardConfig config) : config_(config), monitor_(config.monitor) {
    // A sequence of passing probes must also be safe under normal monitoring.
    if (!std::isfinite(config.catastrophic_kl) || !std::isfinite(config.rolling_kl_limit) ||
        !std::isfinite(config.cusum_limit) || config.cusum_limit <= 0.0 ||
        !(config.recovery_kl >= 0.0 && config.recovery_kl <= config.monitor.cusum_reference &&
          config.recovery_kl < config.catastrophic_kl &&
          config.recovery_kl < 0.5 * config.rolling_kl_limit) ||
        config.probe_interval == 0 || config.recovery_probes == 0) {
        throw std::invalid_argument("Invalid drift guard configuration");
    }
}

GuardState DriftGuard::disable(Trigger cause) noexcept {
    state_ = GuardState::FallbackDisabled;
    trigger_ = cause;
    cooldown_ = config_.probe_interval;
    passed_probes_ = 0;
    return state_;
}

GuardState DriftGuard::skip_round() noexcept {
    if (state_ == GuardState::FallbackDisabled && --cooldown_ == 0) {
        // Retain the fault for inspection throughout cooldown. Start the
        // detector afresh only when the first recovery probe becomes due.
        monitor_.reset_detection();
        state_ = GuardState::ProbeRecovery;
    }
    return state_;
}

GuardState DriftGuard::update(const Metrics& observation) noexcept {
    if (state_ == GuardState::FallbackDisabled) {
        return skip_round();
    }
    monitor_.update(observation);
    if (!observation.valid()) {
        return disable(Trigger::InvalidInput);
    }
    if (observation.kl >= config_.catastrophic_kl) {
        return disable(Trigger::CatastrophicKL);
    }
    if (state_ == GuardState::ProbeRecovery) {
        if (observation.kl > config_.recovery_kl) {
            return disable(Trigger::FailedProbe);
        }
        if (++passed_probes_ == config_.recovery_probes) {
            state_ = GuardState::Healthy;
        }
        return state_;
    }

    if (monitor_.rolling_kl() >= config_.rolling_kl_limit) {
        return disable(Trigger::RollingKL);
    }
    if (monitor_.cusum() >= config_.cusum_limit) {
        return disable(Trigger::Cusum);
    }
    const bool warning = monitor_.rolling_kl() >= 0.5 * config_.rolling_kl_limit ||
                         monitor_.cusum() >= 0.5 * config_.cusum_limit;
    state_ = warning ? GuardState::Warning : GuardState::Healthy;
    return state_;
}

void DriftGuard::reset() noexcept {
    monitor_.reset();
    state_ = GuardState::Healthy;
    trigger_ = Trigger::None;
    cooldown_ = passed_probes_ = 0;
}

}  // namespace draft_kl
