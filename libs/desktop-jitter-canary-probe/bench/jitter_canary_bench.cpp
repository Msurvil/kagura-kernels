#include "jitter_canary/probe.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

namespace bench {

using Clock = std::chrono::steady_clock;
using Nanoseconds = std::chrono::duration<double, std::nano>;
using jitter_canary::JitterCanaryProbe;
using namespace std::chrono_literals;

void require(bool ok) {
    if (!ok) {
        std::fputs("Benchmark precondition failed\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

void measure_reads(const JitterCanaryProbe& probe, const char* label) {
    constexpr unsigned reads = 2'000'000;
    std::array<double, 9> timings{};
    std::uint64_t checksum = 0;
    for (auto& ns : timings) {
        const auto start = Clock::now();
        for (unsigned i = 0; i < reads; ++i) {
            const auto s = probe.snapshot();
            checksum += s.sample_count + s.last_jitter_us + s.p50_us + s.p95_us +
                        s.p99_us + s.recommended_workers;
        }
        ns = Nanoseconds(Clock::now() - start).count() / reads;
    }
    std::sort(timings.begin(), timings.end());
    const double median = timings[timings.size() / 2];
    std::printf("%s snapshot median %.2f ns/read (%.1f M reads/s, checksum %llu)\n",
                label, median, 1000.0 / median, static_cast<unsigned long long>(checksum));
}

void measure_live() {
    constexpr unsigned width = 1000;
    JitterCanaryProbe live({.window_size = width});
    bench::require(live.start());
    const auto timeout = Clock::now() + 30s;
    while (live.snapshot().sample_count < 20) {
        bench::require(Clock::now() < timeout);
        std::this_thread::sleep_for(1ms);
    }
    bench::measure_reads(live, "Live");

    // Collect a fresh window without the busy read loop.
    const auto start = Clock::now();
    const auto target = live.snapshot().sample_count + width;
    while (live.snapshot().sample_count < target) {
        bench::require(Clock::now() < timeout);
        std::this_thread::sleep_for(5ms);
    }
    live.stop();
    const auto s = live.snapshot();
    const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    std::printf("Host 1 ms timer, last %u wakes, %.3f s collection, P50/P95/P99 %llu/%llu/%llu us\n",
                width, elapsed, static_cast<unsigned long long>(s.p50_us),
                static_cast<unsigned long long>(s.p95_us), static_cast<unsigned long long>(s.p99_us));
}

void measure_reaction() {
    const jitter_canary::ProbeConfig config{};
    JitterCanaryProbe replay(config);
    std::array<double, 1001> timings{};
    for (auto& ns : timings) {
        bench::require(replay.reset());
        for (unsigned i = 0; i < config.window_size; ++i) {
            bench::require(replay.inject_jitter(80));
        }
        bench::require(replay.inject_jitter(4000));
        bench::require(replay.snapshot().recommended_workers == config.max_workers);
        const auto start = Clock::now();
        bench::require(replay.inject_jitter(4000));
        const auto workers = replay.snapshot().recommended_workers;
        ns = Nanoseconds(Clock::now() - start).count();
        bench::require(workers == config.max_workers / 2);
    }
    std::sort(timings.begin(), timings.end());
    const auto cut = replay.snapshot();
    while (replay.snapshot().recommended_workers == cut.recommended_workers) {
        bench::require(replay.inject_jitter(80));
        bench::require(replay.snapshot().sample_count - cut.sample_count <= 500);
    }
    const auto recovery = replay.snapshot().sample_count - cut.sample_count;
    std::printf("AIMD %u -> %u on spike %llu, median triggering write + read %.1f ns, "
                "first +1 after %llu calm samples\n",
                config.max_workers, cut.recommended_workers,
                static_cast<unsigned long long>(cut.sample_count - config.window_size),
                timings[timings.size() / 2], static_cast<unsigned long long>(recovery));
    bench::measure_reads(replay, "Idle");
}

} // namespace bench

int main() {
    bench::measure_reaction();
    bench::measure_live();
}
