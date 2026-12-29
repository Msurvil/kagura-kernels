#pragma once

#include "record.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace nvme_telemetry {

enum class OverflowPolicy { overwrite_oldest, drop_newest };

class IoTelemetryRing {
public:
    explicit IoTelemetryRing(std::size_t capacity,
                             OverflowPolicy policy = OverflowPolicy::overwrite_oldest);

    // Each attempt targets one slot. A collision with an in-flight transfer
    // drops the incoming record, so producers never wait for another thread.
    [[nodiscard]] bool try_push(const IoRequestRecord& record) noexcept;

    // Collect in reservation order. During concurrent writes, a scan can
    // miss in-flight or replaced records. Drain releases the copied slots.
    [[nodiscard]] std::vector<IoRequestRecord> snapshot() const;
    [[nodiscard]] std::vector<IoRequestRecord> drain();

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t overwritten() const noexcept {
        return overwritten_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t dropped() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

private:
    using Tag = std::atomic<std::uint64_t>;
    static_assert(Tag::is_always_lock_free);

    std::vector<IoRequestRecord> collect(bool consume) const;
    const std::size_t capacity_;
    const OverflowPolicy policy_;
    std::unique_ptr<IoRequestRecord[]> records_;
    std::unique_ptr<Tag[]> tags_;
    alignas(64) Tag next_{1};
    alignas(64) Tag overwritten_{0};
    alignas(64) Tag dropped_{0};
};

} // namespace nvme_telemetry
