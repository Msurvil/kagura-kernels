#include <cancel_gen/mock.hpp>
#include "detail.hpp"

#include <algorithm>
#include <cstring>

namespace cancel_gen {

Mock::Mock(Config config, std::span<const std::byte> source) : io(config), source_(source) {}

void Mock::dispatch() {
    auto& p = *io.impl_;
    std::lock_guard lock(p.mutex);
    p.sweep();
    while (p.start()) {}
}

bool Mock::post(Ticket ticket, Outcome outcome, std::uint32_t partial_bytes) {
    auto& p = *io.impl_;
    std::lock_guard lock(p.mutex);
    if (ticket.index >= p.config.capacity) return false;
    auto& slot = p.slots[ticket.index];
    if (slot.result.ticket != ticket || slot.posted || !slot.issued ||
        (slot.state != detail::State::Submitted && slot.state != detail::State::Canceling)) return false;

    const auto& request = slot.result.request;
    if (outcome == Outcome::automatic) {
        const bool canceled = slot.cancel.load(std::memory_order_acquire) ||
                              request.generation != io.generation();
        outcome = canceled ? Outcome::aborted : Outcome::success;
    }
    const auto available = request.offset < source_.size()
        ? std::min<std::size_t>(request.bytes, source_.size() - static_cast<std::size_t>(request.offset))
        : 0;
    const bool aborted = outcome == Outcome::aborted;
    if (partial_bytes > available || (!aborted && partial_bytes)) return false;
    const auto bytes = outcome == Outcome::success ? static_cast<std::uint32_t>(available) : partial_bytes;
    if (bytes) std::memcpy(slot.buffer, source_.data() + request.offset, bytes);
    p.post(slot, bytes, aborted || outcome == Outcome::failure ? 1u : 0u, aborted);
    return true;
}

std::size_t Mock::drain(std::size_t limit) {
    auto& p = *io.impl_;
    std::lock_guard lock(p.mutex);
    p.sweep();
    return p.drain(limit);
}

} // namespace cancel_gen
