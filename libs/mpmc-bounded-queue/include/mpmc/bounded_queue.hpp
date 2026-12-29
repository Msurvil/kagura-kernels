// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mpmc {

template<class T>
class bounded_queue {
    using ticket = std::uint64_t;
    static_assert(std::atomic<ticket>::is_always_lock_free,
                  "bounded_queue requires lock-free 64-bit atomics");
    static_assert(std::is_nothrow_destructible_v<T>);

    // The padding belongs to the counter, so even the payload starts on
    // another line. Over-aligned payloads retain their natural alignment.
    struct alignas(64) counter {
        std::atomic<ticket> value{0};
    };

    struct slot {
        counter sequence;
        alignas(T) std::byte storage[sizeof(T)];

        T* object() noexcept {
            return std::launder(reinterpret_cast<T*>(storage));
        }
    };

    enum class side { push, pop };
    struct reservation {
        ticket first;
        std::size_t count;
    };

    static constexpr ticket half_range = ticket{1} << 63;

    static std::size_t checked_mask(std::size_t n) {
        if (n < 2 || !std::has_single_bit(n) || n >= half_range) {
            throw std::invalid_argument("capacity must be a power of two in [2, 2^63)");
        }
        return n - 1;
    }

    const std::size_t mask_;
    std::unique_ptr<slot[]> slots_;
    counter enqueue_pos;
    counter dequeue_pos;

    slot& at(ticket pos) noexcept {
        return slots_[static_cast<std::size_t>(pos) & mask_];
    }

    // At ticket p, a producer waits for sequence p, and a consumer for p+1.
    // Only sequence transfers ownership of storage. The cursor CAS just
    // allocates distinct tickets, including a whole available batch prefix.
    template<side Side, bool RetryContention = true>
    reservation claim(std::size_t limit) noexcept {
        if (limit == 0) {
            return {};
        }
        const std::size_t bound = limit < capacity() ? limit : capacity();
        auto& cursor = Side == side::push ? enqueue_pos.value : dequeue_pos.value;
        const auto distance = [this](ticket pos) {
            const ticket expected = pos + (Side == side::pop ? 1 : 0);
            return at(pos).sequence.value.load(std::memory_order_acquire) - expected;
        };
        ticket first = cursor.load(std::memory_order_relaxed);
        for (;;) {
            // Read the unsigned difference modulo 2^64. A sequence behind
            // the ticket means unavailable, ahead means the cursor is stale.
            const ticket delta = distance(first);
            if (delta >= half_range) {
                return {};
            }
            if (delta == 0) {
                std::size_t count = 1;
                while (count < bound && distance(first + count) == 0) {
                    ++count;
                }
                if (cursor.compare_exchange_strong(first, first + count,
                                                   std::memory_order_relaxed,
                                                   std::memory_order_relaxed)) {
                    return {first, count};
                }
                // CAS failure updated first to the competing cursor.
            } else if constexpr (RetryContention) {
                first = cursor.load(std::memory_order_relaxed);
            }
            if constexpr (!RetryContention) {
                return {};
            }
        }
    }

    template<class... Args>
    void publish(ticket pos, Args&&... args) noexcept {
        slot& s = at(pos);
        std::construct_at(reinterpret_cast<T*>(s.storage), std::forward<Args>(args)...);
        s.sequence.value.store(pos + 1, std::memory_order_release);
    }

    void consume(ticket pos, T& out) noexcept {
        slot& s = at(pos);
        T* item = s.object();
        out = std::move(*item);
        std::destroy_at(item);
        s.sequence.value.store(pos + capacity(), std::memory_order_release);
    }

    template<side Side>
    reservation spin(std::size_t attempts, const std::atomic_bool* cancel) noexcept {
        [[maybe_unused]] unsigned pauses = 1;
        while (attempts != 0) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                return {};
            }
            const auto r = claim<Side, false>(1);
            if (r.count || --attempts == 0) {
                return r;
            }
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
            if (pauses <= 64) {
                for (unsigned i = 0; i < pauses; ++i) {
                    _mm_pause();
                }
                pauses *= 2;
                continue;
            }
#endif
            std::this_thread::yield();
        }
        return {};
    }

public:
    explicit bounded_queue(std::size_t capacity)
        : mask_(checked_mask(capacity)), slots_(new slot[capacity]) {
        for (std::size_t i = 0; i < capacity; ++i) {
            slots_[i].sequence.value.store(i, std::memory_order_relaxed);
        }
    }

    bounded_queue(const bounded_queue&) = delete;
    bounded_queue& operator=(const bounded_queue&) = delete;
    bounded_queue(bounded_queue&&) = delete;
    bounded_queue& operator=(bounded_queue&&) = delete;

    // All threads must have stopped using the queue before destruction.
    ~bounded_queue() {
        const ticket end = enqueue_pos.value.load(std::memory_order_relaxed);
        for (ticket p = dequeue_pos.value.load(std::memory_order_relaxed); p != end; ++p) {
            std::destroy_at(at(p).object());
        }
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return mask_ + 1; }

    // Cursor snapshots include reservations and can be stale under contention.
    [[nodiscard]] std::size_t approx_size() const noexcept {
        const ticket head = dequeue_pos.value.load(std::memory_order_relaxed);
        const ticket size = enqueue_pos.value.load(std::memory_order_relaxed) - head;
        return size < capacity() ? static_cast<std::size_t>(size) : capacity();
    }

    [[nodiscard]] bool empty() const noexcept { return approx_size() == 0; }
    [[nodiscard]] bool full() const noexcept { return approx_size() == capacity(); }

    // A claimed ticket cannot be rolled back. Constrain each operation to
    // the nonthrowing construction or assignment it actually performs.
    template<class... Args>
        requires std::is_nothrow_constructible_v<T, Args...>
    [[nodiscard]] bool emplace(Args&&... args) noexcept {
        const auto r = claim<side::push>(1);
        if (!r.count) {
            return false;
        }
        publish(r.first, std::forward<Args>(args)...);
        return true;
    }

    [[nodiscard]] bool try_push(const T& item) noexcept
        requires std::is_nothrow_copy_constructible_v<T> {
        return emplace(item);
    }

    [[nodiscard]] bool try_push(T&& item) noexcept
        requires std::is_nothrow_move_constructible_v<T> {
        return emplace(std::move(item));
    }

    [[nodiscard]] bool try_pop(T& out) noexcept
        requires std::is_nothrow_move_assignable_v<T> {
        const auto r = claim<side::pop>(1);
        if (!r.count) {
            return false;
        }
        consume(r.first, out);
        return true;
    }

    // Move from mutable input, copy from const input. Only the returned
    // prefix is touched, even if the request spans the end of the ring.
    template<class U>
        requires (std::is_same_v<U, T> || std::is_same_v<U, const T>) &&
                 std::is_nothrow_constructible_v<T, U&&>
    [[nodiscard]] std::size_t try_push_batch(U* items, std::size_t count) noexcept {
        const auto r = claim<side::push>(count);
        for (std::size_t i = 0; i < r.count; ++i) {
            publish(r.first + i, std::move(items[i]));
        }
        return r.count;
    }

    [[nodiscard]] std::size_t try_pop_batch(T* out, std::size_t count) noexcept
        requires std::is_nothrow_move_assignable_v<T> {
        const auto r = claim<side::pop>(count);
        for (std::size_t i = 0; i < r.count; ++i) {
            consume(r.first + i, out[i]);
        }
        return r.count;
    }

    template<class U>
        requires std::is_nothrow_constructible_v<T, U&&>
    [[nodiscard]] bool push_spin(U&& item, std::size_t max_attempts,
                                 const std::atomic_bool* cancel = nullptr) noexcept {
        const auto r = spin<side::push>(max_attempts, cancel);
        if (!r.count) {
            return false;
        }
        publish(r.first, std::forward<U>(item));
        return true;
    }

    [[nodiscard]] bool pop_spin(T& out, std::size_t max_attempts,
                                const std::atomic_bool* cancel = nullptr) noexcept
        requires std::is_nothrow_move_assignable_v<T> {
        const auto r = spin<side::pop>(max_attempts, cancel);
        if (!r.count) {
            return false;
        }
        consume(r.first, out);
        return true;
    }
};

} // namespace mpmc
