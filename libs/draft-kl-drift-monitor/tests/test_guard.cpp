#include "draft_kl/guard.hpp"
#include "test_support.hpp"

int main() {
    using draft_kl::GuardState;
    using draft_kl::Trigger;
    constexpr draft_kl::Metrics zero{0.0, 0.0, true};
    draft_kl::GuardConfig config;
    config.monitor = {2, 1.0, 0.25};
    config.cusum_limit = 1.0;
    draft_kl::DriftGuard guard(config);
    CHECK(guard.drafting_enabled() && !guard.probe_due());
    CHECK(guard.skip_round() == GuardState::Healthy);
    CHECK(guard.update({0.5, 0.1, true}) == GuardState::Warning);
    CHECK(guard.drafting_enabled());
    CHECK(guard.update(zero) == GuardState::Healthy);
    CHECK(guard.monitor().cusum() == 0.0);
    CHECK(guard.monitor().ewma_kl() == 0.0);
    CHECK(guard.update({0.5, 0.1, false}) == GuardState::Healthy);
    CHECK(guard.update({1.5, 0.2, false}) == GuardState::FallbackDisabled);
    CHECK(guard.last_trigger() == Trigger::RollingKL);
    CHECK(!guard.drafting_enabled() && !guard.probe_due());
    guard.reset();
    CHECK(guard.state() == GuardState::Healthy && guard.last_trigger() == Trigger::None);
    CHECK(guard.monitor().lifetime().count == 0);

    // Isolate CUSUM while the window stays below its warning threshold.
    config.rolling_kl_limit = 2.0;
    draft_kl::DriftGuard sustained(config);
    constexpr draft_kl::Metrics shifted{0.5, 0.1, false};
    CHECK(sustained.update(shifted) == GuardState::Healthy);
    CHECK(sustained.update(shifted) == GuardState::Warning);
    CHECK(sustained.update(shifted) == GuardState::Warning);
    CHECK(sustained.update(shifted) == GuardState::FallbackDisabled);
    CHECK(sustained.last_trigger() == Trigger::Cusum);

    // A single crossing must trip even if both aggregate signals stay low.
    config.cusum_limit = 100.0;
    config.monitor.window_size = 32;
    draft_kl::DriftGuard spike(config);
    for (int i = 0; i < 32; ++i) {
        spike.update(zero);
    }
    CHECK(spike.update({5.0, 0.4, false}) == GuardState::FallbackDisabled);
    CHECK(spike.last_trigger() == Trigger::CatastrophicKL);
    CHECK(spike.monitor().rolling_kl() < 0.2);
}
