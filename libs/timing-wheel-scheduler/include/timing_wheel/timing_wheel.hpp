// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace timing_wheel {

struct TimerHandle {
    std::uint32_t index = (std::numeric_limits<std::uint32_t>::max)();
    std::uint64_t generation = 0;

    [[nodiscard]] explicit operator bool() const noexcept { return generation != 0; }
    bool operator==(const TimerHandle&) const = default;
};

// Single owner. All node storage is acquired during construction.
class TimingWheel {
public:
    using tick_type = std::uint64_t;
    using tag_type = std::uint64_t;
    static constexpr tick_type max_delay = (tick_type{1} << 26) - 1;

    explicit TimingWheel(std::size_t capacity, tick_type initial_tick = 0)
        : nodes_(checked_capacity(capacity)), now_(initial_tick) {
        for (auto i = static_cast<Index>(capacity); i > 0; --i) {
            nodes_[i - 1].next = free_;
            free_ = i - 1;
        }
    }

    TimingWheel(const TimingWheel&) = delete;
    TimingWheel& operator=(const TimingWheel&) = delete;

    [[nodiscard]] tick_type now_tick() const noexcept { return now_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return nodes_.size(); }

    // Invalid handle on exhaustion, out-of-range delay or absolute tick overflow.
    [[nodiscard]] TimerHandle schedule_after(tick_type delay_ticks, tag_type user_tag) noexcept {
        if (free_ == none || delay_ticks > max_delay ||
            delay_ticks > (std::numeric_limits<tick_type>::max)() - now_) {
            return {};
        }
        const Index i = free_;
        Node& node = nodes_[i];
        free_ = node.next;
        ++node.generation;
        node.deadline = now_ + delay_ticks;
        node.tag = user_tag;
        append(i);
        ++size_;
        return {i, node.generation};
    }

    [[nodiscard]] bool cancel(TimerHandle handle) noexcept {
        if (handle.index >= nodes_.size()) {
            return false;
        }
        const Node& node = nodes_[handle.index];
        if (node.bucket == none || node.generation != handle.generation) {
            return false;
        }
        release(handle.index);
        return true;
    }

    // Calls callback(deadline, tag) in FIFO order within each tick. The node is
    // already free and now_tick() equals deadline throughout that callback.
    // Backward or nested advances return false without changing the wheel.
    template<class Callback>
    bool advance_to(tick_type target, Callback&& callback) {
        if (advancing_ || target < now_) {
            return false;
        }
        advancing_ = true;
        struct Reset {
            bool& flag;
            ~Reset() { flag = false; }
        } reset{advancing_};

        while (size_ != 0) {
            const Index id = first_bucket();
            Bucket& bucket = buckets_[id];
            const tick_type first = nodes_[bucket.head].deadline;
            const tick_type start = first & ~(width(id) - 1);
            if (start > target) {
                break;
            }
            now_ = start;
            if (id >= level1) {
                cascade(id);
                continue;
            }
            // Re-read head after each callback. It can cancel peers, schedule
            // more timers (including delay zero), or throw.
            while (bucket.head != none) {
                const tag_type tag = nodes_[bucket.head].tag;
                release(bucket.head);
                callback(start, tag);
            }
        }
        now_ = target;
        return true;
    }

    [[nodiscard]] std::optional<tick_type> next_expiry_tick() const noexcept {
        if (size_ == 0) {
            return std::nullopt;
        }
        const Index id = first_bucket();
        const Bucket& bucket = buckets_[id];
        if (id < level1) {
            return nodes_[bucket.head].deadline;
        }
        // Cancellation never scans. Repair a missing minimum only when a
        // caller actually needs the exact deadline of this coarse bucket.
        if (bucket.minimum == none) {
            Index best = bucket.head;
            for (Index i = nodes_[best].next; i != none; i = nodes_[i].next) {
                if (nodes_[i].deadline < nodes_[best].deadline) {
                    best = i;
                }
            }
            bucket.minimum = best;
        }
        return nodes_[bucket.minimum].deadline;
    }

    [[nodiscard]] bool verify_invariants() const noexcept;

private:
    using Index = std::uint32_t;
    static constexpr Index none = (std::numeric_limits<Index>::max)();
    static constexpr Index level1 = 256;
    static constexpr Index level2 = level1 + 64;
    static constexpr Index level3 = level2 + 64;
    static constexpr Index slots = level3 + 64;
    static constexpr tick_type unit1 = 256;
    static constexpr tick_type unit2 = unit1 * 64;
    static constexpr tick_type unit3 = unit2 * 64;
    static constexpr auto last_generation = (std::numeric_limits<std::uint64_t>::max)();

    struct Node {
        tick_type deadline = 0;
        tag_type tag = 0;
        std::uint64_t generation = 0;
        Index prev = none;
        Index next = none;
        Index bucket = none;
    };

    struct Bucket {
        Index head = none;
        Index tail = none;
        mutable Index minimum = none;
    };

    static std::size_t checked_capacity(std::size_t n) {
        if (n > none) {
            throw std::length_error("TimingWheel capacity exceeds index range");
        }
        return n;
    }

    // Use the highest differing digit, so each deadline has exactly one
    // possible bucket even if it was scheduled at several different times.
    // Only the top level can wrap within one scheduling horizon.
    [[nodiscard]] Index bucket_for(tick_type deadline) const noexcept {
        const tick_type diff = deadline ^ now_;
        if (diff < unit1) {
            return static_cast<Index>(deadline & 255);
        }
        if (diff < unit2) {
            return level1 + static_cast<Index>((deadline / unit1) & 63);
        }
        if (diff < unit3) {
            return level2 + static_cast<Index>((deadline / unit2) & 63);
        }
        return level3 + static_cast<Index>((deadline / unit3) & 63);
    }

    static constexpr tick_type width(Index id) noexcept {
        return id < level1 ? 1 : id < level2 ? unit1 : id < level3 ? unit2 : unit3;
    }

    static constexpr std::uint64_t bit(Index id) noexcept {
        return std::uint64_t{1} << (id % 64);
    }

    // Earlier levels precede every later level. Within the top level, the
    // current digit denotes that digit in the NEXT revolution, so it is last.
    [[nodiscard]] Index first_bucket() const noexcept {
        for (Index word = 0; word < level3 / 64; ++word) {
            if (occupied_[word] != 0) {
                return word * 64 + static_cast<Index>(std::countr_zero(occupied_[word]));
            }
        }
        const auto top = occupied_[level3 / 64];
        const auto digit = (now_ / unit3) & 63;
        const auto later = top & (~std::uint64_t{1} << digit);
        return level3 + static_cast<Index>(std::countr_zero(later != 0 ? later : top));
    }

    void append(Index i) noexcept {
        Node& node = nodes_[i];
        const Index id = bucket_for(node.deadline);
        Bucket& bucket = buckets_[id];
        node.bucket = id;
        node.prev = bucket.tail;
        node.next = none;
        if (bucket.tail == none) {
            occupied_[id / 64] |= bit(id);
            bucket.head = bucket.minimum = i;
        } else {
            nodes_[bucket.tail].next = i;
            if (bucket.minimum != none && node.deadline < nodes_[bucket.minimum].deadline) {
                bucket.minimum = i;
            }
        }
        bucket.tail = i;
    }

    void release(Index i) noexcept {
        Node& node = nodes_[i];
        const Index id = node.bucket;
        Bucket& bucket = buckets_[id];
        if (node.prev == none) {
            bucket.head = node.next;
        } else {
            nodes_[node.prev].next = node.next;
        }
        if (node.next == none) {
            bucket.tail = node.prev;
        } else {
            nodes_[node.next].prev = node.prev;
        }
        if (bucket.minimum == i) {
            // Preserve the cache for bursts of identical timeouts.
            bucket.minimum = node.next != none && nodes_[node.next].deadline == node.deadline
                ? node.next : none;
        }
        if (bucket.head == none) {
            occupied_[id / 64] &= ~bit(id);
        }
        node.bucket = none;
        // Retire the slot permanently instead of ever reissuing a generation.
        if (node.generation != last_generation) {
            node.next = free_;
            free_ = i;
        }
        --size_;
    }

    void cascade(Index id) noexcept {
        Index i = buckets_[id].head;
        buckets_[id] = {};
        occupied_[id / 64] &= ~bit(id);
        while (i != none) {
            const Index next = nodes_[i].next;
            append(i);
            i = next;
        }
    }

    std::vector<Node> nodes_;
    std::array<Bucket, slots> buckets_{};
    std::array<std::uint64_t, slots / 64> occupied_{};
    tick_type now_;
    std::size_t size_ = 0;
    Index free_ = none;
    bool advancing_ = false;
};

inline bool TimingWheel::verify_invariants() const noexcept {
    std::size_t live = 0;
    for (Index id = 0; id < slots; ++id) {
        const Bucket& bucket = buckets_[id];
        if (((occupied_[id / 64] & bit(id)) != 0) != (bucket.head != none)) {
            return false;
        }
        Index prev = none;
        bool found_minimum = bucket.minimum == none;
        tick_type minimum = (std::numeric_limits<tick_type>::max)();
        for (Index i = bucket.head; i != none; i = nodes_[i].next) {
            if (i >= nodes_.size() || ++live > nodes_.size()) {
                return false;
            }
            const Node& node = nodes_[i];
            if (node.bucket != id || node.prev != prev || node.generation == 0 ||
                node.deadline < now_ || node.deadline - now_ > max_delay ||
                bucket_for(node.deadline) != id) {
                return false;
            }
            if (node.deadline < minimum) {
                minimum = node.deadline;
            }
            found_minimum |= i == bucket.minimum;
            prev = i;
        }
        if (prev != bucket.tail || !found_minimum ||
            (bucket.minimum != none && nodes_[bucket.minimum].deadline != minimum)) {
            return false;
        }
    }
    if (live != size_) {
        return false;
    }
    std::size_t accounted = live;
    for (Index i = free_; i != none; i = nodes_[i].next) {
        if (i >= nodes_.size() || ++accounted > nodes_.size() ||
            nodes_[i].bucket != none || nodes_[i].generation == last_generation) {
            return false;
        }
    }
    for (const auto& node : nodes_) {
        if (node.bucket == none && node.generation == last_generation) {
            ++accounted;
        }
    }
    return accounted == nodes_.size();
}

} // namespace timing_wheel
