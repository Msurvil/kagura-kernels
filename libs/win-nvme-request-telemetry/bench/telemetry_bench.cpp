#include "../support/allocation_probe.hpp"
#include "nvme_telemetry/telemetry.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <latch>
#include <thread>

using namespace nvme_telemetry;

namespace {

constexpr unsigned requests = 250'000;
constexpr unsigned samples = 9;
constexpr unsigned ring_size = 4096;
constexpr unsigned producers = 4;
constexpr unsigned per_thread = 65'536;
constexpr double target_ns = 30.0;

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

bool capture(IoTelemetryRing& ring, const MonotonicClock& clock,
             unsigned id, std::uint16_t lane) noexcept {
    IoRequestRecord r;
    r.request_id = id;
    r.lane = lane;
    r.layer = static_cast<std::uint16_t>(id);
    r.bytes = 8192;
    r.subblocks = 2;
    return r.stamp(Stage::enqueue, clock) && r.stamp(Stage::submit, clock) &&
           r.stamp(Stage::first_subblock_done, clock) &&
           r.stamp(Stage::last_subblock_done, clock) &&
           r.stamp(Stage::h2d_ready, clock) && ring.try_push(r);
}

template<class Run>
double median_ns(const MonotonicClock& clock, Run run) {
    run();
    std::array<std::uint64_t, samples> times{};
    for (auto& time : times) {
        const auto start = clock.now_ns();
        run();
        time = clock.now_ns() - start;
    }
    std::sort(times.begin(), times.end());
    return static_cast<double>(times[samples / 2]) / requests;
}

void concurrent_run(const MonotonicClock& clock) {
    constexpr auto total = producers * per_thread;
    IoTelemetryRing ring(total);
    std::latch ready(producers), go(1), done(producers);
    std::array<std::thread, producers> threads;
    std::array<bool, producers> success{};
    for (unsigned p = 0; p < producers; ++p) {
        threads[p] = std::thread([&, p] {
            ready.count_down();
            go.wait();
            bool ok = true;
            for (unsigned i = 0; i < per_thread; ++i) {
                ok &= capture(ring, clock, p * per_thread + i, static_cast<std::uint16_t>(p));
            }
            success[p] = ok;
            done.count_down();
        });
    }
    ready.wait();
    const auto before = probe::allocations();
    const auto start = clock.now_ns();
    go.count_down();
    done.wait();
    const auto elapsed = clock.now_ns() - start;
    const auto allocations = probe::allocations() - before;
    for (auto& thread : threads) thread.join();
    for (const auto ok : success) require(ok, "concurrent capture failed");
    require(allocations == 0, "concurrent hot path allocated");
    require(ring.overwritten() == 0 && ring.dropped() == 0, "concurrent record loss");

    const auto records = ring.drain();
    require(records.size() == total, "incorrect concurrent record count");
    std::array<unsigned, producers> next{};
    for (const auto& r : records) {
        require(r.succeeded() && r.lane < producers && r.subblocks == 2 && r.bytes == 8192 &&
                r.layer == static_cast<std::uint16_t>(r.request_id), "invalid concurrent payload");
        require(r.request_id == r.lane * per_thread + next[r.lane]++, "producer sequence error");
    }
    for (const auto n : next) require(n == per_thread, "missing producer records");
    std::printf("producers=%u verified=%u throughput=%.3f M requests/s allocations=%zu "
                "dropped=0 overwritten=0\n",
                producers, total, total * 1e3 / static_cast<double>(elapsed), allocations);
}

} // namespace

int main() {
    MonotonicClock clock;
    IoTelemetryRing ring(ring_size);
    std::uint64_t last = 0;
    const auto before = probe::allocations();
    const auto stamp = median_ns(clock, [&] {
        for (unsigned i = 0; i < requests; ++i) {
            const auto now = clock.now_ns();
            require(now >= last, "clock regression");
            last = now;
        }
    });
    const auto publish = median_ns(clock, [&] {
        IoRequestRecord record{0, 1, 2, 3, 4, 5, 8192, 2, 0, 0, IoRequestRecord::complete_mask};
        for (unsigned i = 0; i < requests; ++i) {
            record.request_id = i;
            require(ring.try_push(record), "single producer write failed");
        }
    });
    const auto lifecycle = median_ns(clock, [&] {
        for (unsigned i = 0; i < requests; ++i) {
            require(capture(ring, clock, i, 0), "single producer capture failed");
        }
    });
    const auto allocations = probe::allocations() - before;
    require(allocations == 0, "single producer hot path allocated");
    require(ring.dropped() == 0 && ring.overwritten() == 2 * (samples + 1) * requests - ring_size,
            "incorrect overwrite accounting");
    const auto retained = ring.drain();
    require(retained.size() == ring_size, "incorrect retained count");
    for (unsigned i = 0; i < ring_size; ++i) {
        require(retained[i].succeeded() && retained[i].request_id == requests - ring_size + i,
                "invalid retained record");
    }
    std::printf("median of %u runs x %u requests, capacity=%u\n", samples, requests, ring_size);
    std::printf("stamp=%.2f ns publish=%.2f ns lifecycle=%.2f ns/request "
                "(%.2f ns/event including publication) allocations=%zu\n",
                stamp, publish, lifecycle, lifecycle / 5, allocations);
    concurrent_run(clock);
    require(stamp < target_ns && publish < target_ns && lifecycle / 5 < target_ns,
            "single-producer 30 ns/event budget exceeded");
}
