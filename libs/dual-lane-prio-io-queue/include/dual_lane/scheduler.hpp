// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <system_error>

namespace dual_lane {

enum class Lane { Foreground, Background };

struct Options {
    std::size_t foreground_workers = 2;
    std::size_t background_workers = 4;
    std::size_t max_bg_inflight_bytes = 64 * 1024 * 1024;
    std::size_t max_bg_inflight_requests = 4;
};

// An infinite, byte-addressed device. Byte i equals i modulo 256.
// A lane latency of microseconds::max() stalls that lane until cancellation.
struct SimulatedDevice {
    std::chrono::microseconds foreground_latency{};
    std::chrono::microseconds background_latency{};
    std::chrono::microseconds per_mib{};
};

struct IoResult {
    std::error_code error;
    std::size_t bytes{};
    std::shared_ptr<const std::byte[]> buffer;

    [[nodiscard]] std::span<const std::byte> data() const noexcept {
        return {buffer.get(), bytes};
    }
};

struct LaneStats {
    std::size_t queued_requests;
    std::size_t inflight_requests;
    std::size_t inflight_bytes;
    std::size_t peak_inflight_requests;
    std::size_t peak_inflight_bytes;
    // Includes requests retained by tokens and buffers retained by results.
    std::size_t live_requests;
    std::size_t live_buffers;
};

namespace detail {
struct Request;
class Channel;
} // namespace detail

// Copies refer to one operation. Dropping a token does not cancel the read.
class IoToken {
public:
    [[nodiscard]] IoResult wait_one() const;
    [[nodiscard]] std::optional<IoResult> try_poll() const;
    // True only for the caller that first requests cancellation before completion.
    bool cancel() const;

private:
    friend class Scheduler;
    explicit IoToken(std::shared_ptr<detail::Request> request);
    std::shared_ptr<detail::Request> request_;
};

class Scheduler {
public:
    explicit Scheduler(const std::filesystem::path& file, Options options = {});
    explicit Scheduler(SimulatedDevice device, Options options = {});
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // Background reads must fit the configured byte limit. Epochs are ignored
    // on foreground reads. A successful short result denotes end of file.
    [[nodiscard]] IoToken read(Lane lane, std::uint64_t offset, std::size_t bytes,
                               std::uint64_t epoch = 0);
    // Monotonic watermark. Returns the number newly marked for cancellation.
    std::size_t cancel_background_before(std::uint64_t epoch);
    [[nodiscard]] LaneStats stats(Lane lane) const;

private:
    Scheduler(const std::filesystem::path* file, SimulatedDevice device, Options options);
    detail::Channel& channel(Lane lane) const;
    std::shared_ptr<detail::Channel> foreground_;
    std::shared_ptr<detail::Channel> background_;
};

} // namespace dual_lane
