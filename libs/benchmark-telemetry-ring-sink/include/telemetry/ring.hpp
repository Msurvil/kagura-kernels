// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace telemetry {

using StageId = std::uint32_t;
namespace stage {
inline constexpr StageId d2h = 0;
inline constexpr StageId nvme = 1;
inline constexpr StageId cpu_moe = 2;
inline constexpr StageId engram = 3;
inline constexpr StageId h2d = 4;
} // namespace stage

struct Event {
    std::uint64_t latency_ns;
    StageId stage;
    std::uint32_t sequence; // Optional producer tag. The sink aggregates by stage only.
};

class SpscRing {
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

    // Only the owner writes its cursor. A stale peer cursor can only
    // underestimate available space (or events), so refresh at the boundary.
    struct alignas(64) Cursor {
        std::atomic<std::uint64_t> position{0};
        std::uint64_t cached_peer = 0;
    };

    Cursor head_;
    Cursor tail_;
    alignas(64) std::atomic<std::uint64_t> dropped_{0};
    const std::size_t capacity_;
    const std::unique_ptr<Event[]> events_;

    static std::size_t checked_capacity(std::size_t n) {
        if (!std::has_single_bit(n)) {
            throw std::invalid_argument("ring capacity must be a positive power of two");
        }
        return n;
    }

public:
    explicit SpscRing(std::size_t capacity)
        : capacity_(checked_capacity(capacity)), events_(std::make_unique<Event[]>(capacity_)) {}

    // Single producer. Publish only after the whole slot has been written.
    [[nodiscard]] bool try_push(Event event) noexcept {
        const auto head = head_.position.load(std::memory_order_relaxed);
        if (head - head_.cached_peer == capacity_) {
            head_.cached_peer = tail_.position.load(std::memory_order_acquire);
            if (head - head_.cached_peer == capacity_) {
                // Single writer, so no atomic read-modify-write is needed.
                const auto drops = dropped_.load(std::memory_order_relaxed);
                dropped_.store(drops + 1, std::memory_order_relaxed);
                return false;
            }
        }
        events_[head & (capacity_ - 1)] = event;
        head_.position.store(head + 1, std::memory_order_release);
        return true;
    }

    // Single consumer. Release the slot for reuse only after copying it.
    [[nodiscard]] bool try_pop(Event& event) noexcept {
        const auto tail = tail_.position.load(std::memory_order_relaxed);
        if (tail == tail_.cached_peer) {
            tail_.cached_peer = head_.position.load(std::memory_order_acquire);
            if (tail == tail_.cached_peer) {
                return false;
            }
        }
        event = events_[tail & (capacity_ - 1)];
        tail_.position.store(tail + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::uint64_t dropped() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }
};

} // namespace telemetry
