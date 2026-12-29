// SPDX-License-Identifier: MIT
#pragma once

#include "telemetry/snapshot.hpp"

#include <chrono>
#include <exception>
#include <optional>
#include <thread>

namespace telemetry {

struct SinkOptions {
    std::filesystem::path output;
    std::size_t capacity = 65'536;
    std::chrono::milliseconds interval{1000};
    std::filesystem::path baseline{};
    double threshold_pct = 5.0;
};

// One producer calls record(). After it finishes, the owner calls stop() to
// drain accepted events, check worker errors and inspect the final snapshot.
class AsyncSink {
public:
    explicit AsyncSink(SinkOptions options);
    ~AsyncSink();

    AsyncSink(const AsyncSink&) = delete;
    AsyncSink& operator=(const AsyncSink&) = delete;

    [[nodiscard]] bool record(StageId stage, std::uint64_t latency_ns) noexcept {
        return !stopping_.load(std::memory_order_relaxed) &&
               ring_.try_push({latency_ns, stage, 0});
    }

    [[nodiscard]] std::uint64_t dropped() const noexcept { return ring_.dropped(); }
    const Snapshot& stop();

private:
    static_assert(std::atomic<bool>::is_always_lock_free);
    void run() noexcept;
    void publish();
    void join();

    SpscRing ring_;
    std::atomic<bool> stopping_{false};
    const SinkOptions options_;
    std::optional<Snapshot> baseline_;
    std::filesystem::path markdown_path_, json_path_;
    Snapshot snapshot_;
    std::exception_ptr error_;
    std::thread worker_;
};

} // namespace telemetry
