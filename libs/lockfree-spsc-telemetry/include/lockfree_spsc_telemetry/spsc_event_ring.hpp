// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace telemetry {

// One producer owns try_emit, one consumer owns try_drain_batch. The counters
// wrap modulo size_t. A power-of-two capacity keeps slot mapping valid at wrap.
template<class T>
class SpscEventRing {
    static_assert(std::is_default_constructible_v<T>);
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_copy_assignable_v<T>);
    static_assert(std::atomic<std::size_t>::is_always_lock_free);
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

    struct alignas(64) Cursor {
        std::atomic<std::size_t> published{0};
        std::size_t cached_remote{0};
    };

public:
    explicit SpscEventRing(std::size_t capacity)
        : capacity_(capacity), mask_(capacity - 1) {
        if (!std::has_single_bit(capacity)) {
            throw std::invalid_argument("ring capacity must be a nonzero power of two");
        }
        slots_ = std::make_unique<T[]>(capacity);
    }

    [[nodiscard]] bool try_emit(const T& event) noexcept {
        const auto write = producer_.published.load(std::memory_order_relaxed);
        if (write - producer_.cached_remote == capacity_) {
            producer_.cached_remote = consumer_.published.load(std::memory_order_acquire);
            if (write - producer_.cached_remote == capacity_) {
                dropped_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
        slots_[write & mask_] = event;
        producer_.published.store(write + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::size_t try_drain_batch(std::span<T> out) noexcept {
        const auto read = consumer_.published.load(std::memory_order_relaxed);
        auto available = consumer_.cached_remote - read;
        if (available < out.size()) {
            consumer_.cached_remote = producer_.published.load(std::memory_order_acquire);
            available = consumer_.cached_remote - read;
        }
        const auto count = available < out.size() ? available : out.size();
        if (count == 0) {
            return 0;
        }
        const auto start = read & mask_;
        const auto tail = capacity_ - start;
        const auto first = count < tail ? count : tail;
        std::memcpy(out.data(), slots_.get() + start, first * sizeof(T));
        if (first < count) {
            std::memcpy(out.data() + first, slots_.get(), (count - first) * sizeof(T));
        }
        // Only now may the producer reuse these slots.
        consumer_.published.store(read + count, std::memory_order_release);
        return count;
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t dropped() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

private:
    const std::size_t capacity_;
    const std::size_t mask_;
    std::unique_ptr<T[]> slots_;
    Cursor producer_;
    Cursor consumer_;
    alignas(64) std::atomic<std::uint64_t> dropped_{0};
};

} // namespace telemetry
