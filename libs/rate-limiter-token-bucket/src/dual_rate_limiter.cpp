#include <rate_limiter/rate_limiter.hpp>

#include <algorithm>
#include <memory>

namespace rate_limiter {

DualRateLimiter::DualRateLimiter(std::uint64_t rpm, std::uint64_t tpm)
    : DualRateLimiter({rpm, rpm, minute}, {tpm, tpm, minute}) {}

DualRateLimiter::DualRateLimiter(BucketConfig requests, BucketConfig tokens)
    : requests_(requests), tokens_(tokens) {
    static_assert(std::atomic<Slot*>::is_always_lock_free);
    slots_[0].refs.store(1); // The published pointer owns one reference.
}

DualRateLimiter::~DualRateLimiter() {
    auto* slot = overflow_.load();
    while (slot) {
        auto* next = slot->next;
        delete slot;
        slot = next;
    }
}

Nanoseconds DualRateLimiter::max_time_ns() const noexcept {
    return std::min(requests_.max_time_ns(), tokens_.max_time_ns());
}

DualRateLimiter::Slot* DualRateLimiter::reserve_slot() {
    const auto claim = [](Slot& slot) {
        std::uint64_t free = 0;
        return slot.refs.compare_exchange_strong(free, 1);
    };
    for (auto& slot : slots_) {
        if (claim(slot)) {
            return &slot;
        }
    }
    for (auto* slot = overflow_.load(); slot; slot = slot->next) {
        if (claim(*slot)) {
            return slot;
        }
    }
    // Grow only on contention. Nodes stay addressable until destruction so a
    // reader can safely pin even a pointer that has just been unpublished.
    auto* slot = new Slot;
    slot->refs.store(1);
    slot->next = overflow_.load();
    while (!overflow_.compare_exchange_weak(slot->next, slot)) {}
    return slot;
}

Decision DualRateLimiter::update(std::uint64_t tokens, Nanoseconds now_ns, bool refunding) {
    if (now_ns > max_time_ns()) {
        return {false, Decision::never};
    }
    const auto unpin = [](Slot* slot) noexcept { slot->refs.fetch_sub(1); };
    for (;;) {
        // Pin then revalidate before reading non-atomic balances. The pin
        // prevents reuse (and ABA) until after the publication CAS.
        auto* observed = current_.load();
        observed->refs.fetch_add(1);
        std::unique_ptr<Slot, decltype(unpin)> pin(observed, unpin);
        if (current_.load() != observed) {
            continue;
        }
        auto proposed = observed->balances;
        if (refunding) {
            tokens_.credit(proposed.tokens, tokens, now_ns);
        } else {
            const auto rpm = requests_.debit(proposed.requests, 1, now_ns);
            const auto tpm = tokens_.debit(proposed.tokens, tokens, now_ns);
            if (!rpm.allowed || !tpm.allowed) {
                // Discard both tentative debits. Neither was visible to peers.
                return {false, std::max(rpm.retry_after_ns, tpm.retry_after_ns)};
            }
        }
        if (proposed == observed->balances) {
            return {true, 0};
        }

        auto* candidate = reserve_slot();
        candidate->balances = proposed;
        if (current_.compare_exchange_strong(observed, candidate)) {
            unpin(pin.get()); // Drop the old publication's reference.
            return {true, 0};
        }
        unpin(candidate);
    }
}

Decision DualRateLimiter::try_acquire(std::uint64_t estimated_tokens, Nanoseconds now_ns) {
    return update(estimated_tokens, now_ns, false);
}

void DualRateLimiter::refund(std::uint64_t unused_tokens, Nanoseconds now_ns) {
    update(unused_tokens, now_ns, true);
}

} // namespace rate_limiter
