#include "check.hpp"

#include <array>
#include <random>

namespace {

constexpr std::array levels{0.85, 0.55, 0.15};

void transitions(const draft_accept::TunerConfig& config,
                 const std::array<std::size_t, 3>& optimal, bool noisy = false) {
    std::mt19937 engine(87213);
    const auto jitter = [&]() {
        return 2.0 * static_cast<double>(engine()) / static_cast<double>(engine.max()) - 1.0;
    };
    const auto step = [&](draft_accept::AdaptiveWidthTuner& tuner, double alpha) {
        auto timing = test::timing(config.tracker, tuner.width());
        auto rates = test::profile(alpha);
        if (noisy) {
            timing.draft_ms *= 1.0 + 0.02 * jitter();
            timing.verify_ms *= 1.0 + 0.02 * jitter();
            for (auto& p : rates) {
                p += 0.03 * jitter();
            }
        }
        CHECK(tuner.observe(timing, rates));
    };
    for (std::size_t from = 0; from < levels.size(); ++from) {
        for (std::size_t to = 0; to < levels.size(); ++to) {
            if (from == to) {
                continue;
            }
            draft_accept::AdaptiveWidthTuner tuner(config);
            for (int i = 0; i < 240; ++i) {
                step(tuner, levels[from]);
            }
            CHECK(tuner.width() == optimal[from]);
            std::size_t switches = 0;
            int settled = 1;
            for (int round = 1; round <= 240; ++round) {
                const auto previous = tuner.width();
                step(tuner, levels[to]);
                if (tuner.width() != previous) {
                    ++switches;
                }
                if (tuner.width() != optimal[to]) {
                    settled = round + 1;
                }
            }
            std::printf("%s %.2f -> %.2f, M=%zu, settled on round %d, switches=%zu\n",
                        noisy ? "noisy" : "clean", levels[from], levels[to], optimal[to],
                        settled, switches);
            CHECK(settled < 15);
            CHECK(switches == 1);
        }
    }
}

}  // namespace

int main() {
    // Exact maximizers of the constant-alpha geometric sum for each cost model.
    ::transitions({}, {6, 3, 1});
    ::transitions(test::tiered_config(), {8, 3, 1});
    ::transitions(test::tiered_config(), {8, 3, 1}, true);
}
