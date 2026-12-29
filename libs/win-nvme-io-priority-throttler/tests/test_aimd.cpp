#include "check.hpp"
#include <nvme/io_priority_throttler.hpp>

#include <algorithm>
#include <array>
#include <cstdint>

using namespace nvme;

static void percentile_parity() {
    std::array<std::uint64_t, IoPriorityThrottler::max_window_samples> sorted{};
    for (std::uint32_t n = 1; n <= sorted.size(); ++n) {
        ThrottlerConfig cfg;
        cfg.samples_per_window = n;
        IoPriorityThrottler io(cfg);
        for (std::uint32_t pass = 0; pass != 3; ++pass) {
            for (std::uint32_t i = 0; i < n; ++i) {
                const auto latency = pass == 0 ? i * 7919 % 2'003 : (pass == 1 ? i % 7 : 0);
                sorted[i] = latency;
                io.report_foreground_latency(latency);
            }
            std::sort(sorted.begin(), sorted.begin() + n);
            const auto nearest = (n * 99 + 99) / 100;
            CHECK(io.stats().last_p99_us == sorted[nearest - 1]);
            CHECK(io.stats().completed_windows == pass + 1);
        }
    }
}

static void drain_and_recover() {
    ThrottlerConfig cfg;
    cfg.background = {1'000, 1'000};
    cfg.max_bg_inflight_bytes = 101;
    cfg.min_bg_floor_bytes = 12;
    cfg.additive_increase_bytes = 10;
    cfg.p99_watermark_us = 200;
    IoPriorityThrottler io(cfg);
    const auto window = [&](std::uint64_t latency) {
        io.report_foreground_latency(UINT64_MAX);
        for (unsigned i = 1; i < 100; ++i) {
            io.report_foreground_latency(latency);
        }
        CHECK(io.stats().last_p99_us == latency);
    };
    auto a = io.try_acquire(Priority::background, 60, 0);
    auto b = io.try_acquire(Priority::background, 41, 0);
    window(201);
    CHECK(io.stats().bg_target_bytes == 50);
    CHECK(io.stats().bg_cap_bytes == 101);
    b.complete(1);
    CHECK(io.stats().bg_cap_bytes == 60);
    CHECK(!io.try_acquire_background_up_to(1, 1));
    window(201);
    CHECK(io.stats().bg_target_bytes == 25);
    a.complete(2);
    CHECK(io.stats().bg_cap_bytes == 25);
    window(201);
    window(201);
    CHECK(io.stats().bg_target_bytes == 12);
    CHECK(!io.try_acquire(Priority::background, 13, 2));
    for (std::uint64_t i = 1; i <= 200; ++i) {
        window(2'000);
        auto trickle = io.try_acquire_background_up_to(1'000, i * 12'000);
        CHECK(trickle.bytes() == cfg.min_bg_floor_bytes);
        trickle.complete(i * 12'000 + 1);
    }
    window(200);
    CHECK(io.stats().bg_target_bytes == 22);
    for (unsigned i = 0; i != 10; ++i) {
        window(1);
    }
    CHECK(io.stats().bg_cap_bytes == 101);
}

int main() {
    percentile_parity();
    drain_and_recover();
    ThrottlerConfig cfg;
    cfg.max_bg_inflight_bytes = UINT64_MAX;
    cfg.additive_increase_bytes = UINT64_MAX;
    cfg.samples_per_window = 1;
    IoPriorityThrottler io(cfg);
    io.report_foreground_latency(UINT64_MAX);
    CHECK(io.stats().bg_target_bytes == UINT64_MAX / 2);
    io.report_foreground_latency(0);
    CHECK(io.stats().bg_target_bytes == UINT64_MAX);
}
