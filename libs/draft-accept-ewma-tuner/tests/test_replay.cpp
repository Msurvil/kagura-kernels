#include "check.hpp"

#include <bit>
#include <cstdint>
#include <random>

namespace {

void same_bits(double lhs, double rhs) {
    CHECK(std::bit_cast<std::uint64_t>(lhs) == std::bit_cast<std::uint64_t>(rhs));
}

void same_state(const draft_accept::AdaptiveWidthTuner& a,
                const draft_accept::AdaptiveWidthTuner& b) {
    CHECK(a.width() == b.width());
    CHECK(a.candidate() == b.candidate());
    CHECK(a.streak() == b.streak());
    const auto lhs = a.tracker().predict();
    const auto rhs = b.tracker().predict();
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        ::same_bits(lhs[i].expected_accepted, rhs[i].expected_accepted);
        ::same_bits(lhs[i].round_ms, rhs[i].round_ms);
        ::same_bits(lhs[i].tokens_per_ms, rhs[i].tokens_per_ms);
    }
}

}  // namespace

int main() {
    const auto config = test::tiered_config();
    draft_accept::AdaptiveWidthTuner live(config);
    draft_accept::AdaptiveWidthTuner replay(config);
    draft_accept::AdaptiveWidthTuner expanded(config);
    std::mt19937 rng(45987);
    std::size_t last_change = 0;
    int changes = 0;
    for (std::size_t i = 1; i <= 10000; ++i) {
        const auto previous = live.width();
        // Alternate between two streams of prefix outcomes, with periodic probes.
        const std::size_t width = i % 3 == 0 ? 16 : previous;
        const auto timing = test::timing(config.tracker, width);
        const std::size_t threshold = (i / 100) % 2 == 0 ? 95 : 5;
        std::size_t accepted = 0;
        while (accepted < width - 1 && rng() % 100 < threshold) {
            ++accepted;
        }
        CHECK(live.observe_prefix(timing, accepted));
        CHECK(replay.observe_prefix(timing, accepted));
        ::same_state(live, replay);

        auto rates = test::profile(0.0);
        for (std::size_t j = 0; j < accepted; ++j) {
            rates[j] = 1.0;
        }
        const std::size_t seen = accepted < width - 1 ? accepted + 1 : accepted;
        CHECK(expanded.observe(timing, std::span<const double>(rates.data(), seen)));
        ::same_state(live, expanded);
        if (previous != live.width()) {
            CHECK(i - last_change >= config.dwell_rounds);
            ++changes;
            last_change = i;
        }
    }
    CHECK(changes >= 80);
}
