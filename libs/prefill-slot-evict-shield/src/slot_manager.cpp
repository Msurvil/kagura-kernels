#include <evict_shield/slot_manager.hpp>

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace evict_shield {
namespace {

std::size_t checked_capacity(Config config) {
    // Leave room for a power-of-two table at no more than half load.
    constexpr auto max_capacity = std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 2);
    if (config.capacity > no_slot || config.capacity > max_capacity ||
        config.min_decode_floor > config.capacity) {
        throw std::invalid_argument("invalid capacity or Decode floor");
    }
    return config.capacity;
}

std::size_t frequent_limit(std::size_t capacity) noexcept {
    // Leave a probationary region even after a long run of recurring Decode hits.
    return (std::max)(std::size_t{1}, capacity - (capacity + 3) / 4);
}

}  // namespace

SlotManager::SlotManager(Config config)
    : config_(config), slots_(checked_capacity(config)),
      index_(std::bit_ceil(slots_.size() * 2), no_slot) {
    ring(Segment::Free).size = capacity();
    for (std::size_t i = 0; i < capacity(); ++i) {
        append(static_cast<SlotId>(i));
    }
}

bool SlotManager::EnterPrefill(RequestId request, std::size_t token_count) noexcept {
    if (phase_ != Phase::Decode) {
        return false;
    }
    phase_ = Phase::Prefill;
    request_ = request;
    tokens_ = token_count;
    return true;
}

bool SlotManager::ExitPrefill() noexcept {
    if (phase_ != Phase::Prefill) {
        return false;
    }
    phase_ = Phase::Decode;
    return true;
}

Access SlotManager::PrefillStep(ExpertId expert, std::size_t token_index) noexcept {
    if (phase_ != Phase::Prefill) {
        return {Status::WrongPhase};
    }
    if (token_index >= tokens_) {
        return {Status::InvalidToken};
    }
    return access(expert, true, tokens_ - token_index <= config_.tail_tokens);
}

Access SlotManager::DecodeStep(ExpertId expert) noexcept {
    if (phase_ != Phase::Decode) {
        return {Status::WrongPhase};
    }
    return access(expert, false, false);
}

std::size_t SlotManager::home(ExpertId expert) const noexcept {
    // Mix high and low bits even for aligned or strided expert IDs.
    expert ^= expert >> 31;
    expert *= 0x9e3779b97f4a7c15ULL;
    expert ^= expert >> 27;
    expert *= 0xd6e8feb86659fd93ULL;
    expert ^= expert >> 32;
    return static_cast<std::size_t>(expert) & (index_.size() - 1);
}

std::size_t SlotManager::probe(ExpertId expert) const noexcept {
    auto pos = home(expert);
    while (index_[pos] != no_slot && slots_[index_[pos]].expert != expert) {
        pos = (pos + 1) & (index_.size() - 1);
    }
    return pos;
}

void SlotManager::remove_index(ExpertId expert) noexcept {
    // Fill the gap only with entries whose probe path crossed it. This avoids
    // accumulating tombstones across scans much longer than the table.
    const auto mask = index_.size() - 1;
    auto gap = probe(expert);
    for (auto pos = (gap + 1) & mask; index_[pos] != no_slot; pos = (pos + 1) & mask) {
        const auto start = home(slots_[index_[pos]].expert);
        if (((gap - start) & mask) < ((pos - start) & mask)) {
            index_[gap] = index_[pos];
            gap = pos;
        }
    }
    index_[gap] = no_slot;
}

SlotId SlotManager::Lookup(ExpertId expert) const noexcept {
    return index_[probe(expert)];
}

std::optional<Resident> SlotManager::Inspect(SlotId id) const noexcept {
    if (id >= capacity() || slots_[id].segment == Segment::Free) {
        return std::nullopt;
    }
    const auto& slot = slots_[id];
    const auto queue = slot.segment == Segment::Scratch ? Queue::PrefillScratch
                                                       : Queue::DecodeProtected;
    return Resident{slot.expert, queue, slot.pins};
}

SlotManager::Ring& SlotManager::ring(Segment segment) noexcept {
    return rings_[static_cast<std::size_t>(segment)];
}

const SlotManager::Ring& SlotManager::ring(Segment segment) const noexcept {
    return rings_[static_cast<std::size_t>(segment)];
}

std::size_t SlotManager::protected_count() const noexcept {
    return ring(Segment::Admitted).size + ring(Segment::Recent).size +
           ring(Segment::Frequent).size;
}

std::size_t SlotManager::scratch_count() const noexcept {
    return ring(Segment::Scratch).size;
}

void SlotManager::unlink(SlotId id) noexcept {
    auto& slot = slots_[id];
    auto& oldest = ring(slot.segment).oldest;
    if (oldest == id) {
        oldest = slot.next == id ? no_slot : slot.next;
    }
    slots_[slot.prev].next = slot.next;
    slots_[slot.next].prev = slot.prev;
    slot.prev = slot.next = no_slot;
}

void SlotManager::append(SlotId id) noexcept {
    auto& slot = slots_[id];
    auto& oldest = ring(slot.segment).oldest;
    if (oldest == no_slot) {
        oldest = slot.prev = slot.next = id;
    } else {
        slot.prev = slots_[oldest].prev;
        slot.next = oldest;
        slots_[slot.prev].next = id;
        slots_[oldest].prev = id;
    }
}

void SlotManager::move_to(SlotId id, Segment segment) noexcept {
    auto& slot = slots_[id];
    if (slot.pins == 0) {
        unlink(id);
    }
    --ring(slot.segment).size;
    slot.segment = segment;
    ++ring(segment).size;
    if (slot.pins == 0) {
        append(id);
    }
}

bool SlotManager::Pin(SlotId id) noexcept {
    if (id >= capacity() || slots_[id].segment == Segment::Free ||
        slots_[id].pins == (std::numeric_limits<std::uint32_t>::max)()) {
        return false;
    }
    if (slots_[id].pins++ == 0) {
        unlink(id);
        ++pinned_;
    }
    return true;
}

bool SlotManager::Unpin(SlotId id) noexcept {
    if (id >= capacity() || slots_[id].pins == 0) {
        return false;
    }
    if (--slots_[id].pins == 0) {
        --pinned_;
        append(id);
    }
    return true;
}

bool SlotManager::Erase(ExpertId expert) noexcept {
    const auto id = Lookup(expert);
    if (id == no_slot || slots_[id].pins != 0) {
        return false;
    }
    remove_index(expert);
    move_to(id, Segment::Free);
    return true;
}

void SlotManager::touch_decode(SlotId id) noexcept {
    const auto segment = slots_[id].segment;
    if (segment == Segment::Recent && ring(Segment::Frequent).size == frequent_limit(capacity())) {
        const auto demote = ring(Segment::Frequent).oldest;
        if (demote == no_slot) {
            move_to(id, Segment::Recent);
            return;
        }
        move_to(demote, Segment::Recent);
    }
    move_to(id, segment == Segment::Admitted ? Segment::Recent : Segment::Frequent);
}

SlotId SlotManager::victim(bool prefill, bool tail) const noexcept {
    const auto scratch = ring(Segment::Scratch).oldest;
    const auto admitted = ring(Segment::Admitted).oldest;
    const auto recent = ring(Segment::Recent).oldest;
    const auto decode = recent != no_slot ? recent : ring(Segment::Frequent).oldest;

    if (prefill && scratch_count() == capacity() - config_.min_decode_floor) {
        return scratch;
    }
    if (ring(Segment::Free).oldest != no_slot) {
        return ring(Segment::Free).oldest;
    }
    if (!prefill) {
        if (scratch != no_slot) {
            return scratch;
        }
        return admitted != no_slot ? admitted : decode;
    }

    // A tail miss can turn an existing scan slot directly into an admission.
    // Grow the FIFO from past admissions and excess Decode slots. Keep new
    // admissions through this scan while any scratch slot can still rotate.
    if (tail && scratch != no_slot) {
        return scratch;
    }
    if (admitted != no_slot && slots_[admitted].request != request_) {
        return admitted;
    }
    const auto trained = ring(Segment::Recent).size + ring(Segment::Frequent).size;
    if (trained > config_.min_decode_floor && decode != no_slot) {
        return decode;
    }
    return scratch != no_slot ? scratch : admitted;
}

Access SlotManager::access(ExpertId expert, bool prefill, bool tail) noexcept {
    const auto found = Lookup(expert);
    if (found != no_slot) {
        auto& slot = slots_[found];
        Access result{Status::Hit, found};
        if (slot.segment == Segment::Scratch) {
            if (tail || slot.request != request_) {
                slot.request = request_;
                move_to(found, prefill ? Segment::Admitted : Segment::Recent);
                result.promoted = true;
            }
        } else if (!prefill) {
            touch_decode(found);
        }
        return result;
    }

    const auto id = victim(prefill, tail);
    if (id == no_slot) {
        return {Status::Blocked};
    }
    Access result{Status::Inserted, id};
    auto& slot = slots_[id];
    if (slot.segment != Segment::Free) {
        result.evicted = slot.expert;
        remove_index(slot.expert);
    }
    slot.expert = expert;
    slot.request = request_;
    index_[probe(expert)] = id;
    result.promoted = tail;
    move_to(id, prefill ? (tail ? Segment::Admitted : Segment::Scratch) : Segment::Recent);
    return result;
}

bool SlotManager::CheckInvariants() const noexcept {
    // Check table bounds before relying on probe termination and slot indices.
    std::size_t indexed = 0;
    for (const auto id : index_) {
        if (id != no_slot) {
            if (id >= capacity() || slots_[id].segment == Segment::Free) {
                return false;
            }
            ++indexed;
        }
    }
    if (indexed > capacity() || scratch_count() > capacity() - config_.min_decode_floor ||
        ring(Segment::Frequent).size > frequent_limit(capacity())) {
        return false;
    }

    std::array<std::size_t, static_cast<std::size_t>(Segment::Count)> totals{}, available{};
    std::size_t pins = 0;
    for (std::size_t i = 0; i < capacity(); ++i) {
        const auto& slot = slots_[i];
        const auto group = static_cast<std::size_t>(slot.segment);
        if (group >= totals.size() || (slot.segment != Segment::Free && Lookup(slot.expert) != i)) {
            return false;
        }
        ++totals[group];
        if (slot.pins != 0) {
            if (slot.segment == Segment::Free || slot.prev != no_slot || slot.next != no_slot) {
                return false;
            }
            ++pins;
        } else {
            ++available[group];
        }
    }

    for (std::size_t group = 0; group < rings_.size(); ++group) {
        const auto& list = rings_[group];
        auto id = list.oldest;
        if (list.size != totals[group] || (id == no_slot) != (available[group] == 0)) {
            return false;
        }
        for (std::size_t n = 0; n < available[group]; ++n) {
            if (id >= capacity() || (n != 0 && id == list.oldest)) {
                return false;
            }
            const auto& slot = slots_[id];
            if (static_cast<std::size_t>(slot.segment) != group || slot.pins != 0 ||
                slot.next >= capacity() || slots_[slot.next].prev != id) {
                return false;
            }
            id = slot.next;
        }
        if (id != list.oldest) {
            return false;
        }
    }
    return pins == pinned_ && indexed == protected_count() + scratch_count() &&
           indexed + ring(Segment::Free).size == capacity();
}

}  // namespace evict_shield
