#include "check.hpp"
#include <nvme/io_priority_throttler.hpp>

#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace nvme;
using enum Priority;

static void expect_invalid(auto configure) {
    ThrottlerConfig config;
    configure(config);
    try {
        IoPriorityThrottler controller(config);
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
}

int main() {
    static_assert(!std::is_copy_constructible_v<IoPriorityThrottler::Permit>);
    static_assert(std::is_nothrow_move_constructible_v<IoPriorityThrottler::Permit>);
    expect_invalid([](auto& c) { c.max_bg_qd = 0; });
    expect_invalid([](auto& c) { c.min_bg_floor_bytes = 0; });
    expect_invalid([](auto& c) { c.max_bg_inflight_bytes = c.min_bg_floor_bytes - 1; });
    expect_invalid([](auto& c) { c.background.burst_bytes = c.min_bg_floor_bytes - 1; });
    expect_invalid([](auto& c) { c.background.bytes_per_second = 0; });
    expect_invalid([](auto& c) { c.foreground = {0, 1}; });
    expect_invalid([](auto& c) { c.foreground = {1, 0}; });
    expect_invalid([](auto& c) { c.p99_watermark_us = 0; });
    expect_invalid([](auto& c) { c.additive_increase_bytes = 0; });
    expect_invalid([](auto& c) { c.samples_per_window = 0; });
    expect_invalid([](auto& c) { c.samples_per_window = IoPriorityThrottler::max_window_samples + 1; });

    ThrottlerConfig config;
    config.max_bg_inflight_bytes = 100;
    config.min_bg_floor_bytes = 10;
    config.max_bg_qd = 2;
    config.samples_per_window = 1;
    IoPriorityThrottler io(config);
    CHECK(!io.try_acquire(foreground, 0, 0));
    CHECK(!io.try_acquire(background, 0, 0));
    CHECK(!io.try_acquire_background_up_to(0, 0));
    CHECK(!io.try_acquire(background, 101, 0));
    auto a = io.try_acquire(background, 60, 0);
    CHECK(a && a.bytes() == 60);
    CHECK(!io.try_acquire(background, UINT64_MAX, 0));
    CHECK(!io.try_acquire(background, 41, 0));
    auto b = io.try_acquire_background_up_to(41, 0);
    CHECK(b.bytes() == 40 && io.stats().bg_inflight_bytes == 100);
    a.complete(1);
    a.complete(1);
    a.cancel();
    CHECK(!a && a.bytes() == 0 && io.stats().bg_inflight_bytes == 40);
    auto c = io.try_acquire(background, 1, 1);
    CHECK(c && io.stats().bg_qd == 2);
    CHECK(!io.try_acquire(background, 1, 1));
    CHECK(!io.try_acquire_background_up_to(1, 1));
    b = std::move(c);
    CHECK(!c && b.bytes() == 1 && io.stats().bg_inflight_bytes == 1);

    io.pause_background();
    io.pause_background();
    CHECK(io.stats().bg_paused && io.stats().bg_qd == 1);
    CHECK(!io.try_acquire(background, 1, 2));
    CHECK(!io.try_acquire_background_up_to(20, 2));
    auto read = io.try_acquire(foreground, UINT64_MAX, 2);
    CHECK(read);
    read.complete(612);
    read.complete(700);
    CHECK(io.stats().last_p99_us == 610 && io.stats().completed_windows == 1);
    CHECK(io.stats().bg_target_bytes == 50);
    b.cancel();
    io.resume_background();
    CHECK(!io.stats().bg_paused);
    {
        auto held = io.try_acquire(background, 50, 612);
        auto moved = std::move(held);
        CHECK(!held && moved && io.stats().bg_qd == 1);
        auto cancelled = io.try_acquire(foreground, 1, 612);
    }
    CHECK(io.stats().bg_qd == 0 && io.stats().bg_inflight_bytes == 0);
    CHECK(io.stats().completed_windows == 1);
    io.try_acquire(foreground, 1, 612).complete(600);
    CHECK(io.stats().last_p99_us == 0);
}
