#include "draft_kl/guard.hpp"
#include "test_support.hpp"

#include <array>
#include <random>

namespace test {

using Distribution = std::array<double, 32>;

Distribution peaked(std::size_t token, double confidence) {
    Distribution result{};
    result.fill((1.0 - confidence) / 31.0);
    result[token] = confidence;
    return result;
}

void stationary_then_stale_kv() {
    draft_kl::DriftGuard guard;
    std::mt19937 rng(7823);
    Distribution previous{};
    std::size_t token = 0;
    int alarms = 0;
    for (int i = 0; i < 100000; ++i) {
        token = rng() % 32;
        const double target_peak = 0.94 + static_cast<double>(rng() % 41) / 1000.0;
        const double draft_peak = 0.90 + static_cast<double>(rng() % 71) / 1000.0;
        const auto p = test::peaked(token, target_peak);
        previous = test::peaked(token, draft_peak);
        if (guard.update(draft_kl::measure_dense(p, previous)) != draft_kl::GuardState::Healthy) {
            ++alarms;
        }
    }
    CHECK(alarms == 0);
    CHECK(guard.monitor().lifetime().count == 100000);

    // Move the target forward one token while leaving the draft cache stale.
    const auto next = test::peaked((token + 1) % 32, 0.96);
    const auto stale = draft_kl::measure_dense(next, previous);
    CHECK(stale.valid() && std::isfinite(stale.kl) && stale.kl > 5.0 && !stale.top1_match);
    CHECK(guard.update(stale) == draft_kl::GuardState::FallbackDisabled);
    CHECK(guard.last_trigger() == draft_kl::Trigger::CatastrophicKL);
    CHECK(guard.monitor().rolling_kl() < 1.0);
}

void stationary_with_disagreements() {
    draft_kl::DriftGuard guard;
    std::mt19937 rng(1609);
    constexpr std::array target{0.7, 0.3};
    constexpr std::array agree{0.62, 0.38}, disagree{0.3, 0.7};
    bool accumulated = false;
    bool cleared = false;
    for (int i = 0; i < 100000; ++i) {
        const auto& draft = rng() % 8 == 0 ? disagree : agree;
        CHECK(guard.update(draft_kl::measure_dense(target, draft)) == draft_kl::GuardState::Healthy);
        accumulated |= guard.monitor().cusum() > 0.0;
        cleared |= accumulated && guard.monitor().cusum() == 0.0;
    }
    CHECK(cleared);
    CHECK(guard.monitor().lifetime().top1_rate < 0.90);
}

void gradual_domain_mismatch() {
    draft_kl::DriftGuard guard;
    const auto target = test::peaked(7, 0.95);
    bool warned = false;
    for (int step = 0; step <= 180; ++step) {
        const auto draft = test::peaked(7, 0.95 - step * 0.004);
        const auto measurement = draft_kl::measure_dense(target, draft);
        CHECK(measurement.valid() && measurement.top1_match && measurement.kl < 5.0);
        const auto state = guard.update(measurement);
        warned |= state == draft_kl::GuardState::Warning;
        if (!guard.drafting_enabled()) {
            CHECK(warned && guard.last_trigger() == draft_kl::Trigger::Cusum);
            CHECK(guard.monitor().rolling_kl() < 1.0);
            return;
        }
    }
    CHECK(false);
}

void broken_probabilities() {
    draft_kl::DriftGuard guard;
    const auto p = test::peaked(2, 0.95);
    auto q = p;
    q.back() = std::numeric_limits<double>::quiet_NaN();
    CHECK(guard.update(draft_kl::measure_dense(p, q)) == draft_kl::GuardState::FallbackDisabled);
    CHECK(guard.last_trigger() == draft_kl::Trigger::InvalidInput);
    CHECK(guard.monitor().invalid_count() == 1 && guard.monitor().lifetime().count == 0);
    guard.reset();
    q.fill(0.0);
    q[2] = 1.0;
    CHECK(guard.update(draft_kl::measure_dense(p, q)) == draft_kl::GuardState::FallbackDisabled);
    CHECK(guard.last_trigger() == draft_kl::Trigger::CatastrophicKL);
    CHECK(guard.monitor().infinite_kl_count() == 1 && guard.monitor().invalid_count() == 0);
}

}  // namespace test

int main() {
    test::stationary_then_stale_kv();
    test::stationary_with_disagreements();
    test::gradual_domain_mismatch();
    test::broken_probabilities();
}
