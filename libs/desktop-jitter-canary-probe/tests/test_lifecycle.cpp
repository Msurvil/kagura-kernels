#include "check.hpp"

namespace lifecycle {

using namespace std::chrono_literals;

void wait_for_samples(const jitter_canary::JitterCanaryProbe& probe, std::uint64_t count) {
    const auto timeout = std::chrono::steady_clock::now() + 3s;
    while (probe.snapshot().sample_count < count) {
        CHECK(std::chrono::steady_clock::now() < timeout);
        std::this_thread::sleep_for(1ms);
    }
}

} // namespace lifecycle

int main() {
    using namespace std::chrono_literals;
    for (auto period : {1ms, 2ms, 3ms, 4ms, 5ms}) {
        jitter_canary::JitterCanaryProbe probe({.period = period});
        probe.stop();
        test_support::feed(probe, 12);
        CHECK(probe.start());
        CHECK(!probe.start());
        CHECK(!probe.inject_jitter(100));
        CHECK(!probe.reset());
        lifecycle::wait_for_samples(probe, 4);
        probe.stop();
        const auto final_sample = probe.snapshot();
        std::this_thread::sleep_for(2 * period);
        CHECK(probe.snapshot() == final_sample);
        probe.stop();
        CHECK(probe.start());
        lifecycle::wait_for_samples(probe, final_sample.sample_count + 2);
        probe.stop();
        CHECK(probe.reset());
        CHECK(probe.snapshot().sample_count == 0);
        test_support::feed(probe, 9000);
        CHECK(probe.snapshot().recommended_workers == 4);
        CHECK(probe.start()); // destructor must join even an immediate start
    }

    jitter_canary::JitterCanaryProbe probe;
    for (int i = 0; i < 32; ++i) {
        CHECK(probe.start());
        probe.stop();
    }
    CHECK(probe.start());
    lifecycle::wait_for_samples(probe, probe.snapshot().sample_count + 3);
}
