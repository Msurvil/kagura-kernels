// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engram {

enum class PrefetchResult { published, busy, cancelled, failed };

// One producer and one consumer. Neither callback may retain its span or
// recursively acquire a slot. The caller controls worker scheduling and I/O.
class PrefetchRing {
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
                  "PrefetchRing requires lock-free 64-bit atomics");

    static constexpr std::uint64_t empty = UINT64_MAX;
    static constexpr std::uint64_t reading = empty - 1;
    struct alignas(64) Slot {
        std::atomic<std::uint64_t> tag{empty};
        std::vector<std::byte> bytes;
    };

public:
    static constexpr std::uint64_t max_step = reading - 1;

    explicit PrefetchRing(std::size_t slot_bytes) {
        if (slot_bytes == 0) {
            throw std::invalid_argument("Slot size must be positive");
        }
        for (auto& slot : slots_) {
            slot.bytes.resize(slot_bytes);
        }
    }

    // Consumer only. In-flight producers can poll cancelled() during long reads.
    void cancel_before(std::uint64_t step) noexcept {
        if (step > minimum_.load(std::memory_order_relaxed)) {
            minimum_.store(step, std::memory_order_release);
        }
    }

    [[nodiscard]] bool cancelled(std::uint64_t step) const noexcept {
        return step < minimum_.load(std::memory_order_acquire);
    }

    // Producer only. Fill must return true to publish the complete slot.
    template<class Fill>
    [[nodiscard]] PrefetchResult try_prefetch(std::uint64_t step, Fill&& fill) {
        if (step > max_step) {
            return PrefetchResult::failed;
        }
        if (cancelled(step)) {
            return PrefetchResult::cancelled;
        }
        auto& slot = slots_[step & 1];
        auto tag = slot.tag.load(std::memory_order_acquire);
        if (tag != empty) {
            if (tag == reading || !cancelled(tag) ||
                !slot.tag.compare_exchange_strong(tag, empty, std::memory_order_acq_rel)) {
                return PrefetchResult::busy;
            }
        }
        // Empty is writer-owned. A consumer can claim only a published step.
        const bool ok = std::forward<Fill>(fill)(std::span<std::byte>{slot.bytes});
        if (cancelled(step)) {
            return PrefetchResult::cancelled;
        }
        if (!ok) {
            return PrefetchResult::failed;
        }
        slot.tag.store(step, std::memory_order_release);
        return PrefetchResult::published;
    }

    // Consumer only. The acquire pairs with publication. The release after
    // callback completion prevents reuse while the payload is still in use.
    template<class Use>
    [[nodiscard]] bool try_consume(std::uint64_t step, Use&& use) {
        if (step > max_step || cancelled(step)) {
            return false;
        }
        auto& slot = slots_[step & 1];
        if (!slot.tag.compare_exchange_strong(step, reading, std::memory_order_acquire)) {
            return false;
        }
        struct Release {
            Slot& slot;
            ~Release() { slot.tag.store(empty, std::memory_order_release); }
        } release{slot};
        std::forward<Use>(use)(std::span<const std::byte>{slot.bytes});
        return true;
    }

private:
    Slot slots_[2];
    alignas(64) std::atomic<std::uint64_t> minimum_{0};
};

} // namespace engram
