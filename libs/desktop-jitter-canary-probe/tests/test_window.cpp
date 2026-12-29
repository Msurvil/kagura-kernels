#include "check.hpp"

#include <limits>

int main() {
    jitter_canary::JitterCanaryProbe probe;
    const jitter_canary::Snapshot initial{.recommended_workers = 8};
    CHECK(probe.snapshot() == initial);

    test_support::feed(probe, 2);
    test_support::feed(probe, 1);
    CHECK(probe.snapshot().p50_us == 1);
    CHECK(probe.snapshot().p95_us == 2);
    CHECK(probe.snapshot().p99_us == 2);
    for (unsigned i = 3; i <= 100; ++i) {
        test_support::feed(probe, i);
    }
    const jitter_canary::Snapshot first{100, 100, 50, 95, 99, 8};
    CHECK(probe.snapshot() == first);

    constexpr auto huge = std::numeric_limits<std::uint64_t>::max();
    test_support::feed(probe, huge);
    const jitter_canary::Snapshot one_spike{101, huge, 51, 96, 100, 8};
    CHECK(probe.snapshot() == one_spike);
    test_support::feed(probe, huge);
    const jitter_canary::Snapshot two_spikes{102, huge, 52, 97, huge, 4};
    CHECK(probe.snapshot() == two_spikes);
    test_support::feed(probe, 0, 99);
    CHECK(probe.snapshot().p99_us == 0);
    CHECK(probe.reset());
    CHECK(probe.snapshot() == initial);

    jitter_canary::JitterCanaryProbe single({.window_size = 1, .threshold_us = huge});
    test_support::feed(single, huge);
    const jitter_canary::Snapshot full_range{1, huge, huge, huge, huge, 8};
    CHECK(single.snapshot() == full_range);
    test_support::feed(single, 0);
    const jitter_canary::Snapshot cleared{2, 0, 0, 0, 0, 8};
    CHECK(single.snapshot() == cleared);
}
