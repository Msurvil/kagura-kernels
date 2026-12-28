// SPDX-License-Identifier: MIT
#pragma once

#include "hdr_histogram.hpp"
#include "spsc_event_ring.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>

namespace telemetry {

struct TelemetryEvent {
    std::size_t metric;
    std::uint64_t value;
};

// The ring and metrics must outlive the collector. Only the worker drains the
// ring. Neither its control mutex nor its condition variable touches try_emit.
class TelemetryCollector {
public:
    explicit TelemetryCollector(
        SpscEventRing<TelemetryEvent>& ring, std::span<HdrHistogram> metrics,
        std::chrono::microseconds idle_poll = std::chrono::microseconds{100})
        : ring_(ring), metrics_(metrics), idle_poll_(idle_poll) {
        if (metrics.empty() || idle_poll.count() <= 0) {
            throw std::invalid_argument("collector requires metrics and a positive poll interval");
        }
        worker_ = std::thread(&TelemetryCollector::run, this);
    }

    ~TelemetryCollector() { stop(); }

    // Wait for all events published before this call, even during ongoing
    // production. Later events may be included too.
    void flush() {
        std::unique_lock lock(mutex_);
        if (!stopping_) {
            flush_requested_ = true;
            wake_.notify_one();
            flushed_.wait(lock, [this] { return !flush_requested_; });
        }
    }

    // Call from the owner after the producer has finished. Safe to repeat.
    void stop() {
        if (worker_.joinable()) {
            {
                std::lock_guard lock(mutex_);
                stopping_ = true;
            }
            wake_.notify_one();
            worker_.join();
        }
    }

    [[nodiscard]] HistogramSummary snapshot(std::size_t metric) const {
        std::lock_guard lock(mutex_);
        if (metric >= metrics_.size()) {
            throw std::out_of_range("invalid metric");
        }
        return metrics_[metric].summary();
    }

    [[nodiscard]] std::uint64_t rejected() const {
        std::lock_guard lock(mutex_);
        return rejected_;
    }

private:
    std::size_t drain(std::span<TelemetryEvent> batch) noexcept {
        const auto n = ring_.try_drain_batch(batch);
        for (const auto& event : batch.first(n)) {
            if (event.metric >= metrics_.size() || !metrics_[event.metric].record(event.value)) {
                ++rejected_;
            }
        }
        return n;
    }

    void run() {
        std::array<TelemetryEvent, 256> batch;
        for (;;) {
            std::unique_lock lock(mutex_);
            if (stopping_ || flush_requested_) {
                // At most one ring's worth of events could predate the request.
                auto remaining = ring_.capacity();
                while (remaining > 0) {
                    const auto requested = (std::min)(remaining, batch.size());
                    const auto n = drain(std::span{batch}.first(requested));
                    if (n < requested) {
                        break;
                    }
                    remaining -= n;
                }
                flush_requested_ = false;
                flushed_.notify_all();
                if (stopping_) {
                    return;
                }
            } else if (drain(batch) == 0) {
                wake_.wait_for(lock, idle_poll_, [this] { return stopping_ || flush_requested_; });
            }
        }
    }

    SpscEventRing<TelemetryEvent>& ring_;
    std::span<HdrHistogram> metrics_;
    const std::chrono::microseconds idle_poll_;
    mutable std::mutex mutex_;
    std::condition_variable wake_, flushed_;
    bool stopping_{false}, flush_requested_{false};
    std::uint64_t rejected_{0};
    std::thread worker_;
};

} // namespace telemetry
