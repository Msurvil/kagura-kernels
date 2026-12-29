#include <ngram/sync.hpp>

#include <limits>

namespace ngram {

static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

bool Event::ready() const noexcept {
    return backend_ && backend_->test(*this);
}

bool Event::wait() const noexcept {
    return backend_ && backend_->wait_any({this, 1});
}

bool Event::signal(Tick delay) const noexcept {
    return backend_ && backend_->publish(*this, delay);
}

bool SyncBackend::wait_any(std::span<const Event> events) noexcept {
    for (const auto& e : events) {
        if (e.backend_ != this) {
            return false;
        }
    }
    return !events.empty() && wait_some(events);
}

Tick CpuBackend::now() const noexcept {
    const auto elapsed = std::chrono::steady_clock::now() - start_;
    return static_cast<Tick>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
}

bool CpuBackend::publish(const Event& e, Tick delay) noexcept {
    auto expected = ticket(e);
    if (delay != 0 || !fence(e).phase.compare_exchange_strong(
                          expected, ticket(e) + 1, std::memory_order_release,
                          std::memory_order_relaxed)) {
        return false;
    }
    changes_.fetch_add(1, std::memory_order_release);
    changes_.notify_all();
    return true;
}

bool CpuBackend::test(const Event& e) const noexcept {
    return fence(e).phase.load(std::memory_order_acquire) > ticket(e);
}

bool CpuBackend::wait_some(std::span<const Event> events) noexcept {
    for (;;) {
        // Snapshot before scanning. A signal between the scan and the wait
        // changes the comparison value, preventing a missed wakeup.
        const auto before = changes_.load(std::memory_order_acquire);
        for (const auto& e : events) {
            if (test(e)) {
                return true;
            }
        }
        changes_.wait(before, std::memory_order_acquire);
    }
}

bool SimBackend::advance(Tick delta) noexcept {
    if (delta > std::numeric_limits<Tick>::max() - clock_) {
        return false;
    }
    clock_ += delta;
    return true;
}

bool SimBackend::publish(const Event& e, Tick delay) noexcept {
    auto& f = fence(e);
    if (f.phase.load(std::memory_order_relaxed) != ticket(e) || f.scheduled ||
        delay > std::numeric_limits<Tick>::max() - clock_) {
        return false;
    }
    f.due = clock_ + delay;
    f.scheduled = true;
    return true;
}

bool SimBackend::test(const Event& e) const noexcept {
    auto& f = fence(e);
    const auto phase = f.phase.load(std::memory_order_relaxed);
    if (phase == ticket(e) && f.scheduled && f.due <= clock_) {
        f.phase.store(phase + 1, std::memory_order_relaxed);
        return true;
    }
    return phase > ticket(e);
}

bool SimBackend::wait_some(std::span<const Event> events) noexcept {
    Tick earliest = std::numeric_limits<Tick>::max();
    const Event* next = nullptr;
    for (const auto& e : events) {
        if (test(e)) {
            return true;
        }
        const auto& f = fence(e);
        if (f.scheduled && f.due <= earliest) {
            earliest = f.due;
            next = &e;
        }
    }
    if (!next) {
        return false;
    }
    clock_ = earliest;
    return test(*next);
}

} // namespace ngram
