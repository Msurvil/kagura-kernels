// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <utility>

namespace t25 {
namespace detail {

class slot_gate {
    using word = std::uint64_t;
    static_assert(std::atomic<word>::is_always_lock_free,
                  "t25 requires lock-free 64-bit atomics");
    static constexpr word closed = word{1} << 63;
    std::atomic<word> state_{closed};
    std::atomic_flag writing_{};

public:
    static constexpr std::size_t reader_limit = 63;

    // A successful CAS both checks admission and reserves the lowest free bit.
    // The acquire observes the release sequence headed by open().
    [[nodiscard]] word try_pin() noexcept {
        word state = state_.load(std::memory_order_relaxed);
        while (state < closed - 1) { // neither closed nor full
            const word bit = ~state & (state + 1);
            if (state_.compare_exchange_weak(state, state | bit,
                                            std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return bit;
            }
        }
        return 0;
    }

    void unpin(word bit) noexcept {
        // We exclusively own this set bit, so subtraction cannot borrow.
        const word before = state_.fetch_sub(bit, std::memory_order_release);
        if (before == (closed | bit)) {
            state_.notify_one();
        }
    }

    // Only writers take this lock. While holding it they can check the
    // generation without disturbing readers, then close admission if needed.
    void lock() noexcept;
    void unlock() noexcept;
    void close_and_wait() noexcept;
    void open() noexcept;
};

// Zero is reserved for an invalid ticket. An exhausted slot never wraps.
constexpr std::uint64_t next_generation(std::uint64_t current) noexcept {
    return current == (std::numeric_limits<std::uint64_t>::max)() ? 0 : current + 1;
}

} // namespace detail

// A fixed table of immutable resident arrays. The pool must outlive all calls,
// leases and tickets. Each publication transfers an already populated array.
template<class T, class Deleter = std::default_delete<T[]>>
class lease_pool {
public:
    using buffer_type = std::unique_ptr<T[], Deleter>;
    static constexpr std::size_t readers_per_slot = detail::slot_gate::reader_limit;

private:
    static_assert(std::is_same_v<typename buffer_type::pointer, T*>);
    static_assert(std::is_nothrow_default_constructible_v<Deleter> &&
                  std::is_nothrow_move_assignable_v<Deleter>);

    struct alignas(64) slot {
        detail::slot_gate gate;
        buffer_type buffer;
        std::size_t size = 0;
        std::uint64_t generation = 0;
    };

public:
    class lease;

    class ticket {
        friend class lease_pool;
        friend class lease;
        const slot* origin_ = nullptr;
        std::size_t index_ = 0;
        std::uint64_t generation_ = 0;

        ticket(const slot* origin, std::size_t index) noexcept
            : origin_(origin), index_(index), generation_(origin->generation) {}

    public:
        ticket() noexcept = default;
        [[nodiscard]] explicit operator bool() const noexcept { return origin_ != nullptr; }
        [[nodiscard]] std::size_t index() const noexcept { return index_; }
        [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }
        friend bool operator==(const ticket&, const ticket&) = default;
    };

    class lease {
        friend class lease_pool;
        slot* source_ = nullptr;
        std::size_t index_ = 0;
        std::uint64_t bit_ = 0;

        lease(slot* source, std::size_t index, std::uint64_t bit) noexcept
            : source_(source), index_(index), bit_(bit) {}

    public:
        lease() noexcept = default;
        lease(const lease&) = delete;
        lease& operator=(const lease&) = delete;

        lease(lease&& other) noexcept
            : source_(std::exchange(other.source_, nullptr)),
              index_(other.index_), bit_(other.bit_) {}

        lease& operator=(lease&& other) noexcept {
            if (this != &other) {
                reset();
                source_ = std::exchange(other.source_, nullptr);
                index_ = other.index_;
                bit_ = other.bit_;
            }
            return *this;
        }

        ~lease() { reset(); }

        void reset() noexcept {
            if (source_) {
                source_->gate.unpin(bit_);
                source_ = nullptr;
            }
        }

        [[nodiscard]] explicit operator bool() const noexcept { return source_ != nullptr; }
        [[nodiscard]] ticket stamp() const noexcept {
            return source_ ? ticket{source_, index_} : ticket{};
        }

        // Do not let a temporary lease silently produce a dangling view.
        [[nodiscard]] std::span<const T> view() const & noexcept {
            if (!source_) {
                return {};
            }
            return {source_->buffer.get(), source_->size};
        }
        std::span<const T> view() const && = delete;
    };

    explicit lease_pool(std::size_t count)
        : count_(count), slots_(std::make_unique<slot[]>(count)) {}

    lease_pool(const lease_pool&) = delete;
    lease_pool& operator=(const lease_pool&) = delete;
    lease_pool(lease_pool&&) = delete;
    lease_pool& operator=(lease_pool&&) = delete;

    [[nodiscard]] std::size_t capacity() const noexcept { return count_; }

    // Acquire whichever publication is resident, or require an exact ticket.
    [[nodiscard]] lease try_acquire(std::size_t index) noexcept {
        return index < count_ ? pin(index, 0) : lease{};
    }

    [[nodiscard]] lease try_acquire(ticket expected) noexcept {
        return owns(expected) ? pin(expected.index_, expected.generation_) : lease{};
    }

    // On failure the caller's buffer_type is left untouched. The count is in
    // elements and must describe a valid range in the supplied array.
    [[nodiscard]] ticket publish(std::size_t index, buffer_type&& data,
                                 std::size_t count) noexcept {
        return install(index, 0, data, count);
    }

    [[nodiscard]] ticket replace(ticket expected, buffer_type&& data,
                                 std::size_t count) noexcept {
        return owns(expected) ? install(expected.index_, expected.generation_, data, count)
                              : ticket{};
    }

    [[nodiscard]] bool evict(ticket expected) noexcept {
        if (!owns(expected)) {
            return false;
        }
        slot& s = slots_[expected.index_];
        buffer_type retired;
        std::lock_guard guard(s.gate);
        if (!s.buffer || s.generation != expected.generation_) {
            return false;
        }
        s.gate.close_and_wait();
        retired = std::move(s.buffer);
        s.size = 0;
        // Admission stays closed until a later publication. Destruction of
        // retired occurs after the writer guard releases the slot.
        return true;
    }

private:
    std::size_t count_;
    std::unique_ptr<slot[]> slots_;

    [[nodiscard]] bool owns(ticket expected) const noexcept {
        return expected.index_ < count_ && expected.origin_ == &slots_[expected.index_];
    }

    [[nodiscard]] lease pin(std::size_t index, std::uint64_t expected) noexcept {
        slot& s = slots_[index];
        const auto bit = s.gate.try_pin();
        if (!bit) {
            return {};
        }
        // The bitmap could have cycled through close/open before the CAS.
        // Inspect non-atomic metadata only after pinning the current array.
        if (expected != 0 && expected != s.generation) {
            s.gate.unpin(bit);
            return {};
        }
        return {&s, index, bit};
    }

    [[nodiscard]] ticket install(std::size_t index, std::uint64_t expected,
                                 buffer_type& data, std::size_t count) noexcept {
        if (index >= count_ || !data || !count ||
            count > (std::numeric_limits<std::size_t>::max)() / sizeof(T)) {
            return {};
        }
        slot& s = slots_[index];
        buffer_type retired;
        std::lock_guard guard(s.gate);
        if (expected && (!s.buffer || s.generation != expected)) {
            return {};
        }
        const auto next = detail::next_generation(s.generation);
        if (!next) {
            return {};
        }
        s.gate.close_and_wait();
        retired = std::move(s.buffer);
        s.buffer = std::move(data);
        s.size = count;
        s.generation = next;
        s.gate.open();
        return {&s, index};
    }
};

} // namespace t25
