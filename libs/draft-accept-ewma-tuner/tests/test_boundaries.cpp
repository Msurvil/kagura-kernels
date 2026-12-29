#include "check.hpp"

#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {

constexpr auto nan_sample = std::bit_cast<double>(std::uint64_t{0x7ff8000000000001ULL});
constexpr double infinity = std::numeric_limits<double>::infinity();

template <class Modify>
void invalid_config(Modify modify) {
    draft_accept::TunerConfig config;
    modify(config);
    try {
        const draft_accept::AdaptiveWidthTuner tuner(config);
        (void)tuner;
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
}

void unchanged(draft_accept::DualEwma before, draft_accept::DualEwma after) {
    CHECK(before.fast == after.fast && before.slow == after.slow);
}

}  // namespace

int main() {
    ::invalid_config([](auto& c) { c.initial_width = 0; });
    ::invalid_config([](auto& c) { c.initial_width = 17; });
    ::invalid_config([](auto& c) { c.dwell_rounds = 0; });
    ::invalid_config([](auto& c) { c.tracker.tau_slow = c.tracker.tau_fast; });
    ::invalid_config([](auto& c) { c.tracker.initial_alpha = 1.01; });
    for (const double bad : {-0.1, nan_sample, infinity}) {
        ::invalid_config([=](auto& c) { c.tracker.initial_alpha = bad; });
        ::invalid_config([=](auto& c) { c.tracker.draft_ms_per_token = bad; });
        ::invalid_config([=](auto& c) { c.tracker.tau_fast = bad; });
        ::invalid_config([=](auto& c) { c.tracker.tau_slow = bad; });
        ::invalid_config([=](auto& c) { c.tracker.verify_ms.back() = bad; });
        ::invalid_config([=](auto& c) { c.delta_pct = bad; });
    }
    ::invalid_config([](auto& c) { c.tracker.tau_fast = 0.0; });
    ::invalid_config([](auto& c) { c.tracker.verify_ms[0] = 0.0; });

    draft_accept::AdaptiveWidthTuner tuner;
    CHECK(tuner.observe({16, 3.0, 1.1}, test::profile(1.0)));
    CHECK(tuner.streak() == 1);
    const auto saved = tuner;
    const draft_accept::RoundTiming timing{16, 1.6, 1.5};
    const auto rates = test::profile(0.0);
    CHECK(!tuner.observe({0, 0.0, 1.0}, rates));
    CHECK(!tuner.observe({17, 0.0, 1.0}, rates));
    CHECK(!tuner.observe({1, 0.01, 1.0}, rates));
    CHECK(!tuner.observe({16, 0.0, 0.0}, rates));
    CHECK(!tuner.observe_prefix({0, 0.0, 1.0}, 0));
    CHECK(!tuner.observe_prefix({17, 0.0, 1.0}, 16));
    CHECK(!tuner.observe_prefix(timing, 16));
    CHECK(!tuner.observe_prefix(timing, std::numeric_limits<std::size_t>::max()));
    CHECK(!tuner.observe(timing, std::array<double, 16>{}));
    for (const double bad : {-0.01, nan_sample, infinity, std::numeric_limits<double>::max()}) {
        CHECK(!tuner.observe({16, bad, 1.0}, rates));
        CHECK(!tuner.observe({16, 1.0, bad}, rates));
        auto invalid = rates;
        invalid.back() = bad;
        CHECK(!tuner.observe(timing, invalid));
    }
    CHECK(!tuner.observe(timing, test::profile(1.001)));

    CHECK(saved.streak() == tuner.streak());
    CHECK(saved.width() == tuner.width());
    CHECK(saved.candidate() == tuner.candidate());
    ::unchanged(saved.tracker().draft_ms_per_token(), tuner.tracker().draft_ms_per_token());
    for (std::size_t i = 0; i < draft_accept::max_positions; ++i) {
        ::unchanged(saved.tracker().alpha()[i], tuner.tracker().alpha()[i]);
    }
    for (std::size_t i = 0; i < draft_accept::max_width; ++i) {
        ::unchanged(saved.tracker().verify_ms()[i], tuner.tracker().verify_ms()[i]);
    }
}
