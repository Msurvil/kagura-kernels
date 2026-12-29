#include "check.hpp"

int main() {
    jitter_canary::JitterCanaryProbe probe({.window_size = 10, .min_workers = 2,
                                            .max_workers = 19, .clean_windows = 2});
    test_support::feed(probe, 2500, 10);
    CHECK(probe.snapshot().recommended_workers == 19);
    test_support::feed(probe, 2501);
    CHECK(probe.snapshot().recommended_workers == 9);
    test_support::feed(probe, 8000, 9);
    CHECK(probe.snapshot().recommended_workers == 9);
    test_support::feed(probe, 8000);
    CHECK(probe.snapshot().recommended_workers == 4);
    test_support::feed(probe, 8000, 10);
    CHECK(probe.snapshot().recommended_workers == 2);
    test_support::feed(probe, 8000, 20);
    CHECK(probe.snapshot().recommended_workers == 2);

    // The first nine calm samples still share the window with a spike.
    test_support::feed(probe, 25, 9);
    CHECK(probe.snapshot().p99_us == 8000);
    test_support::feed(probe, 25, 19);
    CHECK(probe.snapshot().p99_us == 25);
    CHECK(probe.snapshot().recommended_workers == 2);
    test_support::feed(probe, 25);
    CHECK(probe.snapshot().recommended_workers == 3);
    test_support::feed(probe, 25, 60);
    CHECK(probe.snapshot().recommended_workers == 6);
    test_support::feed(probe, 25, 19);
    test_support::feed(probe, 6000);
    CHECK(probe.snapshot().recommended_workers == 3);
    test_support::feed(probe, 10, 28);
    CHECK(probe.snapshot().recommended_workers == 3);
    test_support::feed(probe, 10, 500);
    CHECK(probe.snapshot().recommended_workers == 19);

    jitter_canary::JitterCanaryProbe fixed({.window_size = 1, .min_workers = 7, .max_workers = 7});
    test_support::feed(fixed, 50000, 20);
    CHECK(fixed.snapshot().recommended_workers == 7);
}
