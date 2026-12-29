#include "check.hpp"

int main() {
    jitter_canary::JitterCanaryProbe probe;
    for (unsigned i = 0; i < 100'000; ++i) {
        test_support::feed(probe, (i * 73u) % 500u);
        const auto s = probe.snapshot();
        CHECK(s.sample_count == i + 1);
        CHECK(s.p50_us <= s.p95_us && s.p95_us <= s.p99_us);
        CHECK(s.p99_us < 500);
        CHECK(s.recommended_workers == 8);
    }

    // With a full 100-tick window one isolated outlier is above P99.
    for (unsigned i = 0; i < 2000; ++i) {
        test_support::feed(probe, i % 100 == 0 ? 9000 : 42);
        CHECK(probe.snapshot().p99_us < 500);
        CHECK(probe.snapshot().recommended_workers == 8);
    }
}
