#include "check.hpp"

#include <algorithm>
#include <array>

int main() {
    constexpr std::uint32_t width = 127;
    constexpr std::uint64_t stride = 0x1'0000'0001ULL;
    jitter_canary::JitterCanaryProbe probe({.window_size = width});
    std::atomic<unsigned> ready{};
    std::atomic<bool> done{};
    std::array<std::thread, 3> readers;
    for (auto& reader : readers) {
        reader = std::thread([&] {
            std::uint64_t prior = 0;
            ++ready;
            do {
                const auto s = probe.snapshot();
                const auto n = s.sample_count;
                CHECK(n >= prior);
                prior = n;
                const auto length = std::min<std::uint64_t>(n, width);
                CHECK(s.last_jitter_us == n * stride);
                CHECK(s.p50_us == (n - length / 2) * stride);
                CHECK(s.p95_us == (n - length * 5 / 100) * stride);
                CHECK(s.p99_us == (n - length / 100) * stride);
                const auto workers = n == 0 ? 8u : n <= width ? 4u : n <= width * 2 ? 2u : 1u;
                CHECK(s.recommended_workers == workers);
            } while (!done.load());
        });
    }
    while (ready.load() != readers.size()) {
        std::this_thread::yield();
    }
    for (std::uint64_t i = 1; i <= 100'000; ++i) {
        test_support::feed(probe, i * stride);
    }
    done.store(true);
    for (auto& reader : readers) {
        reader.join();
    }
    CHECK(probe.snapshot().sample_count == 100'000);

    std::atomic<unsigned> starts{};
    for (auto& contender : readers) {
        contender = std::thread([&] {
            if (probe.start()) {
                ++starts;
            }
        });
    }
    for (auto& contender : readers) {
        contender.join();
    }
    CHECK(starts.load() == 1);
    for (auto& stopper : readers) {
        stopper = std::thread([&] { probe.stop(); });
    }
    for (auto& stopper : readers) {
        stopper.join();
    }
    CHECK(probe.reset());
}
