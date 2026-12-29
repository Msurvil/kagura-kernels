#include "check.hpp"
#include <nvme/io_priority_throttler.hpp>

#include <algorithm>
#include <cstdint>

using namespace nvme;
using enum Priority;

static void fractional_refill() {
    ThrottlerConfig cfg;
    cfg.foreground = {2, 1};
    cfg.background = {3, 4};
    cfg.min_bg_floor_bytes = 1;
    IoPriorityThrottler io(cfg);
    CHECK(!io.try_acquire(background, 5, 0));
    CHECK(io.try_acquire(background, 4, 0));
    CHECK(!io.try_acquire(background, 1, 0));
    CHECK(io.try_acquire(foreground, 1, 0));
    CHECK(!io.try_acquire(foreground, 1, 499'999));
    CHECK(!io.try_acquire(background, 1, 333'333));
    CHECK(io.try_acquire(background, 1, 333'334));
    CHECK(!io.try_acquire(background, 1, 1)); // a stale tick cannot rewind refill
    CHECK(io.try_acquire(foreground, 1, 500'000));
    CHECK(!io.try_acquire(background, 1, 666'666));
    CHECK(io.try_acquire(background, 1, 666'667));
    CHECK(io.try_acquire(background, 1, 1'000'000));
    CHECK(!io.try_acquire(foreground, 2, 1'250'000));
    CHECK(io.try_acquire(foreground, 1, 1'250'000));
    CHECK(!io.try_acquire(foreground, 1, 1'500'000)); // no fractional credit past full
    CHECK(io.try_acquire(background, 4, UINT64_MAX));
    CHECK(!io.try_acquire(background, 1, UINT64_MAX));
}

static void extreme_values() {
    ThrottlerConfig cfg;
    cfg.background = {UINT64_MAX, UINT64_MAX};
    cfg.max_bg_inflight_bytes = UINT64_MAX;
    cfg.min_bg_floor_bytes = 1;
    IoPriorityThrottler io(cfg);
    auto all = io.try_acquire(background, UINT64_MAX, 0);
    CHECK(all && !io.try_acquire(background, 1, 0));
    all.complete(0);
    constexpr auto last_us = UINT64_MAX / 1'000'000 + 1;
    CHECK(io.try_acquire_background_up_to(UINT64_MAX, 999'999).bytes() == UINT64_MAX - last_us);
    CHECK(io.try_acquire_background_up_to(UINT64_MAX, 1'000'000).bytes() == last_us);
    CHECK(io.try_acquire(background, UINT64_MAX, UINT64_MAX));
}

static void compare_to_fixed_point_reference() {
    ThrottlerConfig cfg;
    cfg.background = {12'345'678, 300'000};
    constexpr std::uint64_t scale = 1'000'000;
    const auto full = cfg.background.burst_bytes * scale;
    IoPriorityThrottler io(cfg);
    std::uint64_t credit = full;
    std::uint64_t now = 0;
    for (std::uint64_t i = 1; i <= 20'000; ++i) {
        const auto elapsed = i * 7919 % 30'001;
        const auto request = i * 1009 % 400'003;
        now += elapsed;
        credit = std::min(full, credit + elapsed * cfg.background.bytes_per_second);
        const auto expected = std::min(request, credit / scale);
        auto permit = io.try_acquire_background_up_to(request, now);
        CHECK(permit.bytes() == expected);
        credit -= expected * scale;
    }
}

int main() {
    fractional_refill();
    extreme_values();
    compare_to_fixed_point_reference();
}
