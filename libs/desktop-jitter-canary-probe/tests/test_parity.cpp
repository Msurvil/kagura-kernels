#include "check.hpp"

#include <algorithm>
#include <limits>
#include <random>
#include <vector>

namespace parity {

void compare(std::uint32_t width) {
    const jitter_canary::ProbeConfig config{.window_size = width, .min_workers = 2,
                                            .max_workers = 19, .clean_windows = 2};
    jitter_canary::JitterCanaryProbe probe(config);
    std::mt19937 random(107 + width);
    std::vector<std::uint64_t> trace;
    std::uint32_t high_run = 0;
    std::uint32_t clean_run = 0;
    auto workers = config.max_workers;

    for (std::uint32_t tick = 0; tick < 5 * width + 200; ++tick) {
        std::uint64_t value = random() % 500;
        if (tick < width * 2 + 50) {
            if (tick % 11 == 0) {
                value = std::numeric_limits<std::uint64_t>::max() - random();
            } else if (tick % 3 == 0) {
                value = 2500;
            }
        }
        trace.push_back(value);
        test_support::feed(probe, value);

        // Independent oracle, re-sort the entire trailing slice on every tick.
        const auto length = std::min<std::size_t>(trace.size(), width);
        std::vector<std::uint64_t> sorted(trace.end() - length, trace.end());
        std::sort(sorted.begin(), sorted.end());
        const auto rank = [&](std::size_t percent) {
            const auto above = length * (100 - percent) / 100;
            return sorted[length - above - 1];
        };
        if (rank(99) > config.threshold_us) {
            clean_run = 0;
            if (high_run++ % width == 0) {
                workers = std::max(workers / 2, config.min_workers);
            }
        } else {
            high_run = 0;
            if (++clean_run % (width * config.clean_windows) == 0) {
                workers = std::min(workers + 1, config.max_workers);
            }
        }
        const jitter_canary::Snapshot expected{trace.size(), value, rank(50), rank(95),
                                                rank(99), workers};
        CHECK(probe.snapshot() == expected);
    }
}

} // namespace parity

int main() {
    for (auto width : {1u, 2u, 19u, 49u, 99u, 100u, 101u, 255u, 1024u}) {
        parity::compare(width);
    }
}
