#include "check.hpp"
#include <nvme/io_priority_throttler.hpp>

#include <algorithm>
#include <array>
#include <cstdint>

using namespace nvme;

// A separate ledger stores millionths of a byte and recomputes occupancy
// from live requests. Every operation is checked against the ledger.
static auto replay(std::uint32_t seed) {
    ThrottlerConfig cfg;
    cfg.background = {10'007, 400};
    cfg.max_bg_inflight_bytes = 300;
    cfg.min_bg_floor_bytes = 20;
    cfg.max_bg_qd = 5;
    cfg.additive_increase_bytes = 19;
    cfg.samples_per_window = 1;
    IoPriorityThrottler io(cfg);
    std::array<IoPriorityThrottler::Permit, 9> permits;
    std::array<std::uint64_t, 9> live{};
    constexpr std::uint64_t scale = 1'000'000;
    const auto full = cfg.background.burst_bytes * scale;
    std::uint64_t balance = full;
    std::uint64_t now = 0;
    auto target = cfg.max_bg_inflight_bytes;
    bool paused = false;
    std::array<ThrottlerStats, 500> trace{};
    const auto next = [&] {
        seed = seed * 1664525U + 1013904223U;
        return seed >> 8;
    };

    for (unsigned step = 0; step != 50'000; ++step) {
        const std::uint64_t elapsed = next() % 1301;
        now += elapsed;
        balance = std::min(full, balance + elapsed * cfg.background.bytes_per_second);
        const auto slot = next() % live.size();
        const auto action = next() % 32;
        std::uint64_t bytes = 0;
        std::uint32_t depth = 0;
        for (const auto count : live) {
            bytes += count;
            depth += count != 0;
        }
        if (action == 0) {
            io.pause_background();
            paused = true;
        } else if (action <= 2) {
            io.resume_background();
            paused = false;
        } else if (action <= 7) {
            const bool high = action == 3;
            io.report_foreground_latency(high ? 501 : 500);
            target = high ? std::max(cfg.min_bg_floor_bytes, target / 2)
                          : std::min(cfg.max_bg_inflight_bytes, target + cfg.additive_increase_bytes);
        } else if (live[slot]) {
            permits[slot].complete(now);
            bytes -= live[slot];
            --depth;
            live[slot] = 0;
        } else {
            const std::uint64_t request = next() % 127;
            const bool partial = action > 18;
            auto accepted = std::min(request, balance / scale);
            accepted = std::min(accepted, target > bytes ? target - bytes : 0);
            if (paused || depth >= cfg.max_bg_qd || (!partial && accepted != request)) {
                accepted = 0;
            }
            permits[slot] = partial ? io.try_acquire_background_up_to(request, now)
                                    : io.try_acquire(Priority::background, request, now);
            CHECK(permits[slot].bytes() == accepted);
            live[slot] = accepted;
            bytes += accepted;
            depth += accepted != 0;
            balance -= accepted * scale;
            CHECK(!accepted || bytes <= target);
        }
        const auto state = io.stats();
        CHECK(state.bg_inflight_bytes == bytes && state.bg_qd == depth);
        CHECK(state.bg_paused == paused && state.bg_target_bytes == target);
        CHECK(bytes <= state.bg_cap_bytes && state.bg_cap_bytes <= cfg.max_bg_inflight_bytes);
        CHECK(depth <= cfg.max_bg_qd);
        if (step % 100 == 0) {
            trace[step / 100] = state;
        }
    }
    return trace;
}

int main() {
    const auto trace = replay(98765);
    CHECK(trace == replay(98765));
    CHECK(trace != replay(12345));
}
