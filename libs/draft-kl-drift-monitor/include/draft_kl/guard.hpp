#pragma once

#include "draft_kl/monitor.hpp"

namespace draft_kl {

enum class GuardState { Healthy, Warning, FallbackDisabled, ProbeRecovery };
enum class Trigger { None, InvalidInput, CatastrophicKL, RollingKL, Cusum, FailedProbe };

struct GuardConfig {
    MonitorConfig monitor{};
    double catastrophic_kl = 5.0;
    double rolling_kl_limit = 1.0;
    double cusum_limit = 2.0;
    double recovery_kl = 0.1;
    std::size_t probe_interval = 8;   // Target-only rounds before a probe sequence.
    std::size_t recovery_probes = 3;  // Consecutive passing probes required.
};

class DriftGuard {
public:
    explicit DriftGuard(GuardConfig config = {});

    // Feed one measurement after drafting or shadow probing. The returned
    // state controls the next round. During cooldown this counts as a skip.
    GuardState update(const Metrics& observation) noexcept;
    GuardState skip_round() noexcept;  // Advance a target-only cooldown round.
    void reset() noexcept;

    [[nodiscard]] GuardState state() const noexcept { return state_; }
    [[nodiscard]] Trigger last_trigger() const noexcept { return trigger_; }
    [[nodiscard]] bool drafting_enabled() const noexcept {
        return state_ == GuardState::Healthy || state_ == GuardState::Warning;
    }
    [[nodiscard]] bool probe_due() const noexcept { return state_ == GuardState::ProbeRecovery; }
    [[nodiscard]] const DriftMonitor& monitor() const noexcept { return monitor_; }

private:
    GuardState disable(Trigger cause) noexcept;

    GuardConfig config_;
    DriftMonitor monitor_;
    GuardState state_ = GuardState::Healthy;
    Trigger trigger_ = Trigger::None;
    std::size_t cooldown_ = 0;
    std::size_t passed_probes_ = 0;
};

}  // namespace draft_kl
