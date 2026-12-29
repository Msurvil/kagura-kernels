#include "check.hpp"
#include "l2prefetch/tuner.hpp"

namespace lp = l2prefetch;
using Tuner = lp::StridePrefetchTuner;

int main() {
    Tuner tuner;
    constexpr std::string_view blank = "l2prefetch-v1\n17 -\n50 -\n66 -\n82 -\n144 -\n";
    CHECK(tuner.save_profile() == blank);
    for (auto target : lp::candidates) {
        Tuner trained;
        for (std::size_t i = 0; i < Tuner::warmup_calls; ++i) {
            trained.complete(50, trained.plan(50).setting == target ? 1 : 2);
        }
        const auto profile = trained.save_profile();
        CHECK(tuner.load_profile(profile));
        CHECK(tuner.save_profile() == profile);
        CHECK(tuner.ready(50));
        CHECK(!tuner.ready(66));
        CHECK(tuner.plan(66).measure);
        CHECK(tuner.plan(50).setting == target);
        CHECK(!tuner.plan(50).measure);
    }
    constexpr std::string_view good =
        "l2prefetch-v1\n17 NONE 0\n50 T0 0\n66 T1 8\n82 NTA 4\n144 T0 32\n";
    CHECK(tuner.load_profile(good));
    CHECK(tuner.save_profile() == good);
    for (std::size_t n = 0; n < good.size(); ++n) {
        CHECK(!tuner.load_profile(good.substr(0, n)));
    }
    CHECK(!tuner.load_profile(std::string(good) + "garbage"));
    CHECK(!tuner.load_profile(std::string(good) + '\0'));
    CHECK(!tuner.load_profile("l2prefetch-v2\n17 -\n50 -\n66 -\n82 -\n144 -\n"));
    for (const auto* row : {"17 T0 2", "50 NONE 2", "50 T2 8", "50 NTA 3", "50 T0 04",
                            "50 T0  2", "50 NTA -1", "50 T1 18446744073709551616"}) {
        CHECK(!tuner.load_profile(std::string("l2prefetch-v1\n17 -\n") + row + "\n66 -\n82 -\n144 -\n"));
    }
    CHECK(tuner.save_profile() == good);
    // A restored winner survives the first probe and can later be replaced.
    for (std::size_t i = 1; i <= Tuner::probe_period * Tuner::warmup_calls; ++i) {
        CHECK(tuner.best(144) == lp::Setting{lp::Hint::t0, 32});
        const auto plan = tuner.plan(144);
        CHECK(plan.measure == (i % Tuner::probe_period == 0));
        tuner.complete(144, plan.setting == lp::Setting{} ? 1 : 2);
    }
    CHECK(tuner.best(144) == lp::Setting{});
    CHECK(tuner.load_profile(blank));
    CHECK(!tuner.ready(144));
}
