#include "spec_suffix/hybrid_draft_router.hpp"
#include "support.hpp"

#include <array>
#include <cmath>

using namespace checks;

int main() {
    SuffixAutomaton sam(32);
    feed(sam, {5, 6, 7, 5, 6, 7});
    RouterConfig config;
    config.min_match_len = 3;
    config.min_confidence = 0.3;
    config.neural_us_per_token = 18.0;
    config.blend = true;
    HybridDraftRouter router(config, [](auto, auto, auto out) {
        std::ranges::fill(out, 90U);
        return out.size();
    });
    const auto& stats = router.telemetry();
    CHECK(stats.rounds == 0);
    CHECK(stats.suffix_hit_ratio() == 0);
    CHECK(stats.neural.mean_accepted() == 0);
    CHECK(stats.effective_tokens_per_second() == 0);

    std::array<Token, 5> output{};
    double measured = 0.0;
    const auto first = router.draft(sam, output);
    CHECK(first.suffix_tokens == 3);
    measured += first.draft_us;
    router.finish(4, 5); // three suffix tokens and one neural token
    const auto second = router.draft(sam, output);
    measured += second.draft_us;
    router.finish(1, 2); // rejected before reaching the neural portion
    const auto third = router.draft(sam, std::span(output).first(2));
    measured += third.draft_us;
    router.finish(2, 3);
    const auto fourth = router.draft(sam, std::array<Token, 1>{99}, output);
    measured += fourth.draft_us;
    router.finish(3, 4);

    CHECK(stats.rounds == 4);
    CHECK(stats.emitted == 14);
    CHECK(stats.suffix.rounds == 3);
    CHECK(stats.suffix.proposed == 8);
    CHECK(stats.suffix.accepted == 6);
    CHECK(stats.suffix.mean_accepted() == 2.0);
    CHECK(stats.neural.rounds == 3);
    CHECK(stats.neural.proposed == 9);
    CHECK(stats.neural.accepted == 4);
    CHECK(stats.neural.mean_accepted() == 4.0 / 3.0);
    CHECK(stats.suffix_hit_ratio() == 0.75);
    CHECK(stats.draft_us == measured);
    CHECK(std::abs(stats.saved_us - (17.0 * 18.0 - measured)) < 1.0e-7);
    CHECK(stats.elapsed_us >= stats.draft_us);
    if (stats.elapsed_us > 0.0) {
        CHECK(std::abs(stats.effective_tokens_per_second() * stats.elapsed_us / 1.0e6 - 14.0) < 1.0e-10);
    }
}
