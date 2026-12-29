#include "check.hpp"
#include <nvme/io_priority_throttler.hpp>

#include <array>
#include <barrier>
#include <thread>

using namespace nvme;

int main() {
    ThrottlerConfig cfg;
    cfg.max_bg_qd = 3;
    cfg.max_bg_inflight_bytes = 300;
    cfg.min_bg_floor_bytes = 30;
    cfg.samples_per_window = 1;
    IoPriorityThrottler io(cfg);

    std::array<std::thread, 8> workers;
    std::barrier phase(static_cast<std::ptrdiff_t>(workers.size() + 1));
    for (auto& worker : workers) {
        worker = std::thread([&] {
            for (unsigned round = 0; round != 200; ++round) {
                phase.arrive_and_wait();
                auto request = io.try_acquire(Priority::background, 100, round);
                phase.arrive_and_wait();
                phase.arrive_and_wait();
                CHECK(!io.try_acquire_background_up_to(100, round));
                phase.arrive_and_wait();
                request.complete(round);
                phase.arrive_and_wait();
            }
        });
    }
    for (unsigned round = 0; round != 200; ++round) {
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        CHECK(io.stats().bg_inflight_bytes == 300 && io.stats().bg_qd == 3);
        io.report_foreground_latency(1'000);
        CHECK(io.stats().bg_target_bytes == 150 && io.stats().bg_cap_bytes == 300);
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        phase.arrive_and_wait();
        CHECK(io.stats().bg_inflight_bytes == 0 && io.stats().bg_qd == 0);
        io.report_foreground_latency(100);
    }
    for (auto& worker : workers) {
        worker.join();
    }
    CHECK(io.stats().completed_windows == 400);
}
