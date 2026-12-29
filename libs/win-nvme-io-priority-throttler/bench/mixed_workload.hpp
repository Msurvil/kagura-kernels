#pragma once

#include <nvme/io_priority_throttler.hpp>
#include <nvme/simulated_priority_scheduler.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace workload {

inline constexpr std::uint64_t prefetch_bytes = 64 * 1024;
inline constexpr std::size_t device_depth = 32;
inline constexpr std::uint64_t warmup_us = 200'000;
inline constexpr std::uint64_t duration_us = 4'000'000;
inline constexpr std::uint64_t end_us = warmup_us + duration_us;
inline constexpr std::uint64_t burst_interval_us = 2'000;

struct Results {
    std::vector<std::uint64_t> foreground_us;
    std::uint64_t background_bytes = 0;
    std::vector<nvme::ThrottlerStats> windows;

    bool operator==(const Results&) const = default;

    [[nodiscard]] double background_mb_s() const {
        return static_cast<double>(background_bytes) / duration_us;
    }

    [[nodiscard]] std::uint64_t percentile(unsigned percent) const {
        auto sorted = foreground_us;
        std::sort(sorted.begin(), sorted.end());
        return sorted.at((sorted.size() * percent + 99) / 100 - 1);
    }
};

struct Request {
    nvme::Priority priority{};
    std::uint64_t arrival_us = 0;
    nvme::IoPriorityThrottler::Permit permit;
    std::uint64_t finish_us = 0;
};

// Each command has independent media setup, followed by a serialized FIFO
// transfer. Once submitted to the device a request cannot be reprioritized.
class Device {
public:
    [[nodiscard]] bool full() const { return count_ == device_depth; }
    [[nodiscard]] std::uint64_t next_completion() const {
        return count_ ? fifo_[head_].finish_us : UINT64_MAX;
    }

    void submit(Request request, std::uint64_t now_us) {
        const auto transfer_us = request.priority == nvme::Priority::foreground ? 16U : 64U;
        busy_until_ = std::max(now_us + 192, busy_until_) + transfer_us;
        request.finish_us = busy_until_;
        fifo_[(head_ + count_) % device_depth] = std::move(request);
        ++count_;
    }

    Request complete() {
        auto request = std::move(fifo_[head_]);
        head_ = (head_ + 1) % device_depth;
        --count_;
        return request;
    }

private:
    std::array<Request, device_depth> fifo_{};
    std::size_t head_ = 0;
    std::size_t count_ = 0;
    std::uint64_t busy_until_ = 0;
};

inline Results run(bool throttled, std::uint32_t seed = 12345) {
    using namespace nvme;
    using enum Priority;
    ThrottlerConfig config;
    config.max_bg_inflight_bytes = device_depth * prefetch_bytes;
    IoPriorityThrottler io(config);
    SimulatedPriorityScheduler<Request, 64> ready;
    Device device;
    Results results;
    results.foreground_us.reserve(16 * duration_us / burst_interval_us);
    results.windows.reserve(16 * end_us / burst_interval_us / config.samples_per_window);
    std::uint64_t next_burst = 0;
    unsigned outstanding_reads = 0;

    for (;;) {
        const auto now = std::min(device.next_completion(), next_burst);
        if (now >= end_us && outstanding_reads == 0) {
            break;
        }
        if (now == device.next_completion()) {
            auto done = device.complete();
            done.permit.complete(now);
            if (done.priority == foreground) {
                --outstanding_reads;
                if (done.arrival_us >= warmup_us) {
                    results.foreground_us.push_back(now - done.arrival_us);
                }
                const auto stats = io.stats();
                if (stats.completed_windows > results.windows.size()) {
                    results.windows.push_back(stats);
                }
            } else if (now >= warmup_us && now < end_us) {
                results.background_bytes += prefetch_bytes;
            }
        }
        if (now == next_burst) {
            seed = seed * 1664525U + 1013904223U;
            const auto count = 8 + (seed >> 16) % 9;
            for (unsigned i = 0; i < count; ++i) {
                auto read = throttled ? io.try_acquire(foreground, 4096, now)
                                      : IoPriorityThrottler::Permit{};
                if ((throttled && !read) ||
                    !ready.try_push(foreground, Request{foreground, now, std::move(read)})) {
                    throw std::logic_error("foreground ready queue exhausted");
                }
            }
            outstanding_reads += count;
            next_burst += burst_interval_us;
            if (next_burst == end_us) {
                next_burst = UINT64_MAX;
            }
        }

        // An always-backlogged prefetch source competes for each free slot.
        while (!device.full()) {
            if (ready.size(background) == 0) {
                auto prefetch = throttled ? io.try_acquire(background, prefetch_bytes, now)
                                          : IoPriorityThrottler::Permit{};
                if ((!throttled || prefetch) &&
                    !ready.try_push(background, Request{background, now, std::move(prefetch)})) {
                    throw std::logic_error("background ready queue exhausted");
                }
            }
            auto request = ready.pop();
            if (!request) {
                break;
            }
            device.submit(std::move(*request), now);
        }
    }
    return results;
}

} // namespace workload
