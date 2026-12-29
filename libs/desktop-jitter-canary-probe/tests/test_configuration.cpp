#include "check.hpp"

#include <limits>
#include <stdexcept>

namespace {

void expect_invalid(jitter_canary::ProbeConfig config) {
    try {
        jitter_canary::JitterCanaryProbe probe(config);
    } catch (const std::invalid_argument&) {
        return;
    }
    CHECK(false);
}

} // namespace

int main() {
    using namespace std::chrono_literals;
    using jitter_canary::JitterCanaryProbe;
    ::expect_invalid({.period = -1ms});
    ::expect_invalid({.period = 0ms});
    ::expect_invalid({.period = 6ms});
    ::expect_invalid({.window_size = 0});
    ::expect_invalid({.window_size = JitterCanaryProbe::max_window_size + 1});
    ::expect_invalid({.min_workers = 0});
    ::expect_invalid({.min_workers = 5, .max_workers = 4});
    ::expect_invalid({.max_workers = 0});
    ::expect_invalid({.clean_windows = 0});

    constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
    JitterCanaryProbe probe({.period = 5ms, .window_size = JitterCanaryProbe::max_window_size,
                             .threshold_us = 0, .max_workers = limit, .clean_windows = limit});
    CHECK(probe.snapshot().recommended_workers == limit);
    test_support::feed(probe, 1);
    CHECK(probe.snapshot().recommended_workers == limit / 2);
    test_support::feed(probe, 0, 4096);
    CHECK(probe.snapshot().recommended_workers == limit / 2);
}
