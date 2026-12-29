#include "check.hpp"
#include "l2prefetch/tuner.hpp"

#include <algorithm>

namespace lp = l2prefetch;
using Tuner = lp::StridePrefetchTuner;

int main() {
    Tuner tuner;
    static_assert(lp::candidates.size() == 25);
    static_assert(Tuner::warmup_calls == 125);
    constexpr std::array<lp::Setting, 5> targets{{
        {}, {lp::Hint::nta, 0}, {lp::Hint::t0, 2}, {lp::Hint::t1, 12}, {lp::Hint::nta, 32}
    }};
    std::array<std::array<unsigned, 25>, 5> visits{};
    for (std::size_t tick = 0; tick < Tuner::warmup_calls; ++tick) {
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const auto stride = lp::block_strides[i];
            CHECK(!tuner.ready(stride));
            const auto trial = tuner.plan(stride);
            CHECK(trial.measure);
            CHECK(tuner.plan(stride).setting == trial.setting);
            const auto it = std::find(lp::candidates.begin(), lp::candidates.end(), trial.setting);
            CHECK(it != lp::candidates.end());
            const auto index = static_cast<std::size_t>(it - lp::candidates.begin());
            const auto visit = ++visits[i][index];
            // Two extreme observations in each window reverse the apparent
            // ordering for an arithmetic mean, but leave the median intact.
            const bool winner = trial.setting == targets[i];
            tuner.complete(stride, winner ? (visit <= 2 ? 1000 : 1) : (visit <= 2 ? 0.1 : 2));
        }
    }
    for (std::size_t i = 0; i < targets.size(); ++i) {
        CHECK(tuner.ready(lp::block_strides[i]));
        CHECK(tuner.best(lp::block_strides[i]) == targets[i]);
        for (auto count : visits[i]) {
            CHECK(count == Tuner::window_size);
        }
    }

    // A change in memory behavior replaces the old timings within a window.
    constexpr lp::Setting new_winner{lp::Hint::t1, 24};
    for (std::size_t tick = 1; tick <= Tuner::warmup_calls * Tuner::probe_period; ++tick) {
        const auto trial = tuner.plan(17);
        CHECK(trial.measure == (tick % Tuner::probe_period == 0));
        if (trial.measure) {
            tuner.complete(17, trial.setting == new_winner ? 0.5 : 5);
        } else {
            CHECK(trial.setting == tuner.best(17));
            tuner.complete(17);
        }
    }
    CHECK(tuner.best(17) == new_winner);
    CHECK(tuner.best(50) == targets[1]);

    Tuner tied;
    for (std::size_t i = 0; i < Tuner::warmup_calls; ++i) {
        tied.complete(82, 1);
    }
    CHECK(tied.best(82) == lp::Setting{});
}
