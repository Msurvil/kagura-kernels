// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace numa {

// One owner, arbitrarily many thieves. A failed steal can mean contention.
// Use small, trivially copyable values (e.g. indices or task pointers).
template<class T>
class ChaseLevDeque {
    using Index = std::uint64_t;
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(std::atomic<T>::is_always_lock_free);
    static_assert(std::atomic<Index>::is_always_lock_free);

    static std::size_t checked_mask(std::size_t n) {
        if (!std::has_single_bit(n) || n > (std::numeric_limits<Index>::max)() / 2) {
            throw std::invalid_argument("deque capacity must be a positive power of two");
        }
        return n - 1;
    }

    // Indices wrap modulo 2^64. The live span is always below half the
    // counter range, so a signed difference distinguishes either order.
    static std::int64_t distance(Index b, Index t) noexcept {
        return static_cast<std::int64_t>(b - t);
    }

    const std::size_t mask_;
    // A losing thief can still be reading a slot when the owner reuses it.
    const std::unique_ptr<std::atomic<T>[]> ring_;
    alignas(64) std::atomic<Index> top_{0};
    alignas(64) std::atomic<Index> bottom_{0};

    std::atomic<T>& slot(Index i) noexcept {
        return ring_[static_cast<std::size_t>(i) & mask_];
    }

public:
    explicit ChaseLevDeque(std::size_t capacity)
        : mask_(checked_mask(capacity)), ring_(std::make_unique<std::atomic<T>[]>(capacity)) {}

    [[nodiscard]] std::size_t capacity() const noexcept { return mask_ + 1; }

    [[nodiscard]] bool owner_push_bottom(T item) noexcept {
        const Index b = bottom_.load(std::memory_order_relaxed);
        const Index t = top_.load(std::memory_order_acquire);
        if (b - t >= static_cast<Index>(capacity())) {
            return false;
        }
        slot(b).store(item, std::memory_order_relaxed);
        bottom_.store(b + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::optional<T> owner_pop_bottom() noexcept {
        const Index b = bottom_.load(std::memory_order_relaxed) - 1;
        // Every bottom publication carries earlier pushes to acquiring thieves.
        bottom_.store(b, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const Index t = top_.load(std::memory_order_relaxed);
        if (distance(b, t) < 0) {
            bottom_.store(b + 1, std::memory_order_release);
            return std::nullopt;
        }

        const T item = slot(b).load(std::memory_order_relaxed);
        if (t == b) {
            // Only the winner of this CAS can consume the last item.
            Index expected = t;
            const bool won = top_.compare_exchange_strong(
                expected, t + 1, std::memory_order_seq_cst, std::memory_order_relaxed);
            bottom_.store(b + 1, std::memory_order_release);
            if (!won) {
                return std::nullopt;
            }
        }
        return item;
    }

    [[nodiscard]] std::optional<T> thief_steal_top() noexcept {
        Index t = top_.load(std::memory_order_acquire);
        // Paired with the pop fence. The owner and a thief cannot both
        // overlook the other's index update when racing for the last item.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const Index b = bottom_.load(std::memory_order_acquire);
        if (distance(b, t) <= 0) {
            return std::nullopt;
        }

        const T item = slot(t).load(std::memory_order_relaxed);
        if (top_.compare_exchange_strong(t, t + 1, std::memory_order_seq_cst,
                                        std::memory_order_relaxed)) {
            return item;
        }
        return std::nullopt;
    }
};

} // namespace numa
