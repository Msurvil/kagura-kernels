#include "detail.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace cancel_gen {

static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
static_assert(std::atomic<std::uint32_t>::is_always_lock_free);

Prefetcher::Impl::Impl(Config cfg) : config(cfg), epoch_gen(cfg.initial_generation) {
    constexpr auto max_array = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    const auto largest_stride = std::max<std::size_t>(cfg.slot_bytes, sizeof(Slot));
    if (!cfg.capacity || !cfg.slot_bytes || cfg.capacity > max_array / largest_stride) {
        throw std::invalid_argument("invalid prefetch pool dimensions");
    }
    slots = std::make_unique<Slot[]>(cfg.capacity);
    const auto total = static_cast<std::size_t>(cfg.capacity) * cfg.slot_bytes;
    storage = std::make_unique_for_overwrite<std::byte[]>(total);
    for (std::uint32_t i = 0; i < cfg.capacity; ++i) {
        Slot& slot = slots[i];
        slot.result.ticket.index = i;
        slot.buffer = storage.get() + static_cast<std::size_t>(i) * cfg.slot_bytes;
        free.push(slot);
    }
}

Prefetcher::Prefetcher(Config config) : impl_(std::make_unique<Impl>(config)) {}

Prefetcher::Prefetcher(Config config, const std::filesystem::path& file)
    : Prefetcher(config) {
    impl_->open(file);
}

Prefetcher::~Prefetcher() = default;

std::uint64_t Prefetcher::generation() const noexcept {
    return impl_->epoch_gen.load(std::memory_order_acquire);
}

bool Prefetcher::advance_generation(std::uint64_t new_gen) noexcept {
    auto current = generation();
    while (new_gen > current) {
        if (impl_->epoch_gen.compare_exchange_strong(current, new_gen,
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (!impl_->manual) impl_->wake();
            return true;
        }
    }
    return false;
}

Submit Prefetcher::submit(Request request, Ticket* ticket) {
    auto& p = *impl_;
    constexpr auto max_offset = std::numeric_limits<std::int64_t>::max();
    if (!request.bytes || request.bytes > p.config.slot_bytes ||
        request.offset > static_cast<std::uint64_t>(max_offset) - (request.bytes - 1u))
        return Submit::invalid;
    {
        std::lock_guard lock(p.mutex);
        if (request.generation != generation()) return Submit::stale;
        if (!p.free.head) return Submit::full;
        auto& slot = *p.free.pop();
        assert(slot.state == detail::State::Idle || slot.state == detail::State::Reclaimed);
        slot.state = detail::State::Idle;
        slot.cancel.store(false, std::memory_order_relaxed);
        auto stamp = slot.result.ticket;
        ++stamp.sequence;
        slot.result = {request, stamp, 0, 0};
        slot.state = detail::State::Submitted;
        p.queued.push(slot);
        ++p.stats.submitted;
        if (ticket) *ticket = stamp;
    }
    if (!p.manual) {
#ifdef _WIN32
        p.wake();
#else
        p.jobs.notify_one();
#endif
    }
    return Submit::accepted;
}

Receive Prefetcher::try_receive(std::span<std::byte> destination, Completion& result) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    while (auto* slot = p.ready.head) {
        // This load is the delivery's linearization point with respect to an advance.
        if (slot->result.request.generation != generation()) {
            p.discard_ready();
            continue;
        }
        result = slot->result;
        if (destination.size() < result.bytes) return Receive::too_short;
        if (result.bytes) std::memcpy(destination.data(), slot->buffer, result.bytes);
        if (result.error) ++p.stats.failed;
        else ++p.stats.completed_useful;
        p.reclaim(*p.ready.pop());
        return Receive::ready;
    }
    return Receive::empty;
}

Statistics Prefetcher::statistics() const {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    auto stats = p.stats;
    stats.available = p.free.count;
    stats.queued = p.queued.count;
    stats.in_flight = p.active.count;
    stats.quarantined = p.quarantine.count;
    stats.ready = p.ready.count;
    return stats;
}

void Prefetcher::Impl::reclaim(Slot& slot) {
    assert(!slot.posted && slot.state != State::Reclaimed);
    slot.issued = false;
    slot.state = State::Reclaimed;
    free.push(slot);
}

void Prefetcher::Impl::skip_queued() {
    Slot& slot = *queued.pop();
    ++stats.canceled_before_start;
    stats.wasted_bytes_saved += slot.result.request.bytes;
    reclaim(slot);
}

void Prefetcher::Impl::discard_ready() {
    ++stats.late_completions_discarded;
    reclaim(*ready.pop());
}

void Prefetcher::Impl::quarantine_slot(Slot& slot) {
    assert(slot.state == State::Submitted);
    active.remove(slot);
    slot.state = State::Canceling;
    quarantine.push(slot);
    slot.cancel.store(true, std::memory_order_release);
    ++stats.cancel_attempts;
    if (slot.posted) ++stats.cancel_not_found;
    else if (!manual) cancel_native(slot);
}

void Prefetcher::Impl::sweep() {
    // The queued, active and ready rings are ordered by generation. A single
    // epoch snapshot lets us cancel only their stale prefixes.
    const auto current = epoch_gen.load(std::memory_order_acquire);
    auto stale = [&](const Slot* slot) {
        return slot && (stopping || slot->result.request.generation != current);
    };
    while (stale(active.head)) quarantine_slot(*active.head);
    while (stale(queued.head)) skip_queued();
    while (stale(ready.head)) discard_ready();
}

Prefetcher::Impl::Slot* Prefetcher::Impl::start() {
    while (!stopping && queued.head) {
        if (queued.head->result.request.generation == epoch_gen.load(std::memory_order_acquire)) {
            auto* slot = queued.pop();
            slot->issued = true;
            active.push(*slot);
            return slot;
        }
        skip_queued();
    }
    return nullptr;
}

void Prefetcher::Impl::post(Slot& slot, std::uint32_t bytes, std::uint32_t error, bool aborted) {
    assert(!slot.posted && !slot.next_post && bytes <= slot.result.request.bytes);
    slot.result.bytes = bytes;
    slot.result.error = error;
    slot.aborted = aborted;
    slot.posted = true;
    if (last_post) last_post->next_post = &slot;
    else first_post = &slot;
    last_post = &slot;
}

std::size_t Prefetcher::Impl::drain(std::size_t limit) {
    std::size_t count = 0;
    while (first_post && count < limit) {
        auto* slot = first_post;
        first_post = slot->next_post;
        if (!first_post) last_post = nullptr;
        slot->next_post = nullptr;
        finish(*slot);
        ++count;
    }
    return count;
}

void Prefetcher::Impl::finish(Slot& slot) {
    assert(slot.posted);
    if (slot.state == State::Submitted &&
        (stopping || slot.result.request.generation != epoch_gen.load(std::memory_order_acquire)))
        quarantine_slot(slot);

    slot.posted = false;
    if (slot.state == State::Canceling) {
        quarantine.remove(slot);
        if (slot.aborted) {
            ++stats.canceled_in_flight;
            stats.wasted_bytes_saved += slot.result.request.bytes - slot.result.bytes;
        } else {
            ++stats.late_completions_discarded;
        }
        reclaim(slot);
    } else {
        assert(slot.state == State::Submitted);
        active.remove(slot);
        slot.state = State::Completed;
        ready.push(slot);
    }
}

} // namespace cancel_gen
