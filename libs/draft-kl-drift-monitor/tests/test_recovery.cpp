#include "draft_kl/guard.hpp"
#include "test_support.hpp"

#include <array>

int main() {
    using draft_kl::GuardState;
    using draft_kl::Trigger;
    constexpr std::array target{0.9, 0.1};
    const auto fixed = draft_kl::measure_dense(target, std::array{0.85, 0.15});
    const auto stale = draft_kl::measure_dense(target, std::array{0.0001, 0.9999});
    const auto partial = draft_kl::measure_dense(target, std::array{0.55, 0.45});
    draft_kl::GuardConfig config;
    config.probe_interval = 3;
    config.recovery_probes = 2;
    draft_kl::DriftGuard guard(config);
    CHECK(guard.update(stale) == GuardState::FallbackDisabled);
    CHECK(guard.skip_round() == GuardState::FallbackDisabled);
    CHECK(guard.update(fixed) == GuardState::FallbackDisabled);
    CHECK(guard.monitor().lifetime().count == 1 && guard.monitor().cusum() > 2.0);
    CHECK(guard.skip_round() == GuardState::ProbeRecovery);
    CHECK(guard.probe_due() && !guard.drafting_enabled());
    CHECK(guard.monitor().window().count == 0 && guard.monitor().cusum() == 0.0);
    CHECK(guard.update(fixed) == GuardState::ProbeRecovery);
    CHECK(guard.update(partial) == GuardState::FallbackDisabled);
    CHECK(guard.last_trigger() == Trigger::FailedProbe);

    for (int i = 0; i < 3; ++i) {
        guard.skip_round();
    }
    CHECK(guard.probe_due());
    CHECK(guard.update({}) == GuardState::FallbackDisabled);
    CHECK(guard.last_trigger() == Trigger::InvalidInput);
    for (int i = 0; i < 3; ++i) {
        guard.skip_round();
    }
    CHECK(guard.probe_due());
    CHECK(guard.update({config.recovery_kl, 0.01, true}) == GuardState::ProbeRecovery);
    CHECK(!guard.drafting_enabled());
    CHECK(guard.update(fixed) == GuardState::Healthy);
    CHECK(guard.drafting_enabled() && !guard.probe_due());
    CHECK(guard.monitor().invalid_count() == 1 && guard.monitor().lifetime().count == 5);
    CHECK(guard.monitor().window().count == 2);
    for (int i = 0; i < 100; ++i) {
        CHECK(guard.update(fixed) == GuardState::Healthy);
    }
    CHECK(test::close(guard.monitor().rolling_kl(), fixed.kl));
    CHECK(guard.monitor().cusum() == 0.0);

    config.probe_interval = config.recovery_probes = 1;
    draft_kl::DriftGuard quick(config);
    CHECK(quick.update(stale) == GuardState::FallbackDisabled);
    CHECK(quick.skip_round() == GuardState::ProbeRecovery);
    CHECK(quick.update(fixed) == GuardState::Healthy);
}
