#include "safe_io/slot_table.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace safe_io {
namespace {

using Word = std::uint64_t;
static_assert(std::atomic<Word>::is_always_lock_free);
static_assert(std::atomic<bool>::is_always_lock_free);
// [63:32] generation, [31:5] reuse sequence, [4] two holders,
// [3] final packet claimed, [2:0] state. Armed and Canceling imply a pin.
constexpr Word paired = 16;
constexpr Word final_packet = 8;
constexpr Word state_mask = 7;
constexpr Word identity = ~Word{31};
constexpr Word sequence_mask = 0x07ff'ffff;
constexpr Word closed = Word{1} << 63; // In the separate admission counter.

constexpr State state_of(Word value) noexcept {
    return static_cast<State>(value & state_mask);
}

constexpr Word with_state(Word value, State state) noexcept {
    return (value & identity) | static_cast<Word>(state);
}

constexpr Word tag(Ticket t) noexcept {
    return (Word{t.generation} << 32) | (Word{t.sequence} << 5);
}

constexpr Ticket ticket_of(std::uint32_t index, Word value) noexcept {
    return {index, static_cast<std::uint32_t>(value >> 32),
            static_cast<std::uint32_t>((value >> 5) & sequence_mask)};
}

void wait_until(std::atomic<Word>& counter, Word target) noexcept {
    for (auto value = counter.load(); value != target; value = counter.load()) {
        counter.wait(value);
    }
}

} // namespace

struct alignas(64) SafeIoSlotTable::Slot {
    std::atomic<Word> word{0};
    std::uint64_t offset = 0;
    std::size_t length = 0;
};

SafeIoSlotTable::SafeIoSlotTable(std::size_t capacity, std::size_t buffer_size,
                                 std::unique_ptr<Backend> backend, Handler handler, void* context)
    : capacity_(static_cast<std::uint32_t>(capacity)), buffer_size_(buffer_size),
      backend_(std::move(backend)), handler_(handler), context_(context) {
    if (!backend_ || !capacity || capacity > UINT32_MAX || !buffer_size ||
        buffer_size > UINT32_MAX ||
        capacity > std::numeric_limits<std::size_t>::max() / buffer_size) {
        throw std::invalid_argument("invalid pool dimensions or missing backend");
    }
    slots_ = std::make_unique<Slot[]>(capacity);
    storage_ = std::make_unique_for_overwrite<std::byte[]>(capacity * buffer_size);
    backend_->table_ = this;
    try {
        backend_->start(capacity_);
    } catch (...) {
        backend_->stop();
        throw;
    }
}

SafeIoSlotTable::~SafeIoSlotTable() {
    drain_all_before_destroy();
}

void SafeIoSlotTable::leave_submission() noexcept {
    if (admission_.fetch_sub(1) == closed + 1) {
        admission_.notify_all();
    }
}

SubmitResult SafeIoSlotTable::try_submit(std::uint32_t generation, std::uint64_t offset,
                                         std::size_t bytes) noexcept {
    if (!bytes || bytes > buffer_size_ || offset > INT64_MAX ||
        bytes - 1 > static_cast<Word>(INT64_MAX) - offset) {
        return SubmitResult::invalid;
    }
    auto gate = admission_.load();
    do {
        if (gate & closed) {
            return SubmitResult::closed;
        }
    } while (!admission_.compare_exchange_weak(gate, gate + 1));

    const auto start = cursor_.fetch_add(1) % capacity_;
    for (Word step = 0; step < capacity_; ++step) {
        const auto index = static_cast<std::uint32_t>((start + step) % capacity_);
        auto& slot = slots_[index];
        auto old = slot.word.load();
        if (state_of(old) != State::Free) {
            continue;
        }
        const auto sequence = static_cast<std::uint32_t>(((old >> 5) + 1) & sequence_mask);
        const Ticket ticket{index, generation, sequence};
        const auto armed = with_state(tag(ticket), State::Armed);
        if (!slot.word.compare_exchange_strong(old, armed)) {
            continue;
        }

        inflight_.fetch_add(1);
        accepted_.fetch_add(1);
        slot.offset = offset;
        slot.length = bytes;
        auto* data = storage_.get() + index * buffer_size_;
        const auto error = backend_->issue({ticket, offset, {data, bytes}});
        if (error != 0) {
            // Immediate rejection is the sole path without a backend packet.
            deliver(ticket, Outcome::failed, 0, error);
        }

        auto expected = armed;
        if (!slot.word.compare_exchange_strong(expected, with_state(armed, State::InFlight))) {
            if (state_of(expected) == State::Canceling) {
                // Cancellation arrived before issue returned. We still own the pin.
                dispatch_cancel(index, expected);
            } else {
                release_final(slot);
            }
        }
        leave_submission();
        return SubmitResult::accepted;
    }
    leave_submission();
    return SubmitResult::full;
}

void SafeIoSlotTable::dispatch_cancel(std::uint32_t index, Word claimed) noexcept {
    auto& slot = slots_[index];
    backend_->cancel(index);
    const auto waiting = with_state(claimed, State::Quarantined);
    if (!slot.word.compare_exchange_strong(claimed, waiting)) {
        // The packet won while the backend still had access to the native slot.
        release_final(slot);
    }
}

bool SafeIoSlotTable::claim_cancel(std::uint32_t index,
                                   std::optional<std::uint32_t> generation) noexcept {
    auto& word = slots_[index].word;
    auto current = word.load();
    const auto original = current & identity;
    if (generation && ticket_of(index, current).generation != *generation) {
        return false;
    }
    const auto desired = with_state(current, State::Canceling);
    if (state_of(current) == State::Armed) {
        if (word.compare_exchange_strong(current, desired)) {
            return true;
        }
        // Only an Armed -> InFlight handoff for the same request merits a retry.
        if ((current & identity) != original) {
            return false;
        }
    }
    if (state_of(current) == State::InFlight && word.compare_exchange_strong(current, desired)) {
        dispatch_cancel(index, desired);
        return true;
    }
    return false;
}

std::size_t SafeIoSlotTable::cancel_generation(std::uint32_t generation) noexcept {
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < capacity_; ++i) {
        count += claim_cancel(i, generation);
    }
    return count;
}

bool Backend::deliver(Ticket ticket, Outcome outcome, std::size_t bytes,
                      std::uint32_t error) noexcept {
    return table_->deliver(ticket, outcome, bytes, error);
}

bool SafeIoSlotTable::deliver(Ticket ticket, Outcome outcome, std::size_t bytes,
                              std::uint32_t error) noexcept {
    if (ticket.slot >= capacity_ || ticket.sequence > sequence_mask) {
        invalid_.fetch_add(1);
        return false;
    }
    auto& slot = slots_[ticket.slot];
    auto current = slot.word.load();
    for (;;) {
        const auto state = state_of(current);
        if ((current & identity) != tag(ticket) || state == State::Free ||
            (current & final_packet)) {
            invalid_.fetch_add(1);
            return false;
        }
        auto claimed = with_state(current, State::Quarantined) | final_packet;
        if (state == State::Armed || state == State::Canceling) {
            claimed |= paired;
        }
        if (slot.word.compare_exchange_strong(current, claimed)) {
            break;
        }
    }

    if (bytes > slot.length) {
        invalid_.fetch_add(1);
        outcome = Outcome::failed;
    }
    if (outcome == Outcome::success) {
        succeeded_.fetch_add(1);
    } else {
        bytes = 0;
        if (outcome == Outcome::aborted) {
            aborted_.fetch_add(1);
        } else {
            failed_.fetch_add(1);
        }
    }
    if (handler_) {
        const auto* data = storage_.get() + ticket.slot * buffer_size_;
        handler_(context_, {ticket, slot.offset, outcome, error, {data, bytes}});
    }
    release_final(slot);
    return true;
}

void SafeIoSlotTable::release_final(Slot& slot) noexcept {
    // After packet claim the only possible holders are the callback and the
    // issuing/canceling thread. The first drops the extra pin, the last retires.
    auto current = slot.word.load();
    if ((current & paired) && slot.word.compare_exchange_strong(current, current & ~paired)) {
        return;
    }
    slot.word.store(with_state(current, State::Free));
    if (inflight_.fetch_sub(1) == 1) {
        inflight_.notify_all();
    }
}

void SafeIoSlotTable::drain_all_before_destroy() noexcept {
    if (admission_.fetch_or(closed) & closed) {
        stopped_.wait(false);
        return;
    }
    wait_until(admission_, closed);
    for (std::uint32_t i = 0; i < capacity_; ++i) {
        claim_cancel(i, std::nullopt);
    }
    backend_->begin_drain();
    wait_until(inflight_, 0);
    backend_->stop();
    stopped_.store(true);
    stopped_.notify_all();
}

std::optional<Snapshot> SafeIoSlotTable::inspect(std::size_t index) const noexcept {
    if (index >= capacity_) {
        return std::nullopt;
    }
    const auto value = slots_[index].word.load();
    return Snapshot{state_of(value), ticket_of(static_cast<std::uint32_t>(index), value)};
}

Statistics SafeIoSlotTable::statistics() const noexcept {
    return {accepted_.load(), succeeded_.load(), aborted_.load(), failed_.load(), invalid_.load()};
}

} // namespace safe_io
