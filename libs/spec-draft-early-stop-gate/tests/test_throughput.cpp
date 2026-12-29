#include "check.hpp"
#include "../bench/workloads.hpp"

#include <limits>

struct CountWork {
    std::size_t passes = 0;
    void draft(const replay::Token&) { ++passes; }
    void verify(std::size_t k) { passes += replay::base_passes + k; }
};

int main() {
    using namespace replay;
    constexpr std::size_t tokens = 32768;
    for (auto profile : {Profile::prose, Profile::code, Profile::random_entropy}) {
        for (auto seed : {123u, 9876u, 43210u}) {
            const auto trace = make_trace(profile, tokens, seed);
            auto best_fixed = std::numeric_limits<std::size_t>::max();
            for (const auto strategy : strategies) {
                CountWork work;
                const auto stats = run(trace, tokens, strategy, work);
                CHECK(stats.passes() == work.passes);
                CHECK(stats.accepted + stats.rounds >= tokens);
                CHECK(stats.accepted + stats.rounds <= tokens + max_k);
                if (strategy.fixed_k) {
                    CHECK(stats.drafts == stats.rounds * strategy.fixed_k);
                    best_fixed = std::min(best_fixed, stats.passes());
                } else {
                    CHECK(stats.drafts >= stats.rounds && stats.drafts <= stats.rounds * max_k);
                    CHECK(stats.calibration.samples >= stats.rounds);
                    CHECK(stats.calibration.samples <= stats.drafts);
                    // Compare work per equal output budget without timing noise.
                    CHECK(stats.passes() < best_fixed);
                }
            }
        }
    }
}
