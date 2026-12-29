// SPDX-License-Identifier: MIT
#include <t25/lease_pool.hpp>

namespace t25::detail {

void slot_gate::lock() noexcept {
    while (writing_.test_and_set(std::memory_order_acquire)) {
        writing_.wait(true, std::memory_order_relaxed);
    }
}

void slot_gate::unlock() noexcept {
    writing_.clear(std::memory_order_release);
    writing_.notify_one();
}

void slot_gate::close_and_wait() noexcept {
    // A reader either pinned before this RMW or cannot enter. No new bits
    // can appear, so waiting on any nonempty snapshot cannot miss the drain.
    word state = state_.fetch_or(closed, std::memory_order_acq_rel) | closed;
    while (state != closed) {
        state_.wait(state, std::memory_order_relaxed);
        // All unpins are release RMWs in the sequence ending at the final
        // clear. This load orders reclamation after every reader's accesses.
        state = state_.load(std::memory_order_acquire);
    }
}

void slot_gate::open() noexcept {
    state_.store(0, std::memory_order_release);
}

} // namespace t25::detail
