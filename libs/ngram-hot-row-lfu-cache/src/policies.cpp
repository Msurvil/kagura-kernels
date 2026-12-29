#include "detail.hpp"

#include <algorithm>
#include <bit>

namespace ngram::detail {
namespace {
constexpr Index window = 0;
constexpr Index probation = 1;
constexpr Index protected_list = 2;
} // namespace

void Shard::unlink(Index i, Index bucket) noexcept {
    List& list = lists[bucket];
    const Slot& s = slots[i];
    if (s.prev != none) slots[s.prev].next = s.next;
    else list.front = s.next;
    if (s.next != none) slots[s.next].prev = s.prev;
    else list.back = s.prev;
    if (list.front == none) occupied &= ~(std::uint64_t{1} << bucket);
}

void Shard::push(Index i, Index bucket) noexcept {
    List& list = lists[bucket];
    Slot& s = slots[i];
    s.prev = none;
    s.next = list.front;
    s.bucket = bucket;
    s.epoch = epoch;
    if (list.front != none) slots[list.front].prev = i;
    else list.back = i;
    list.front = i;
    occupied |= std::uint64_t{1} << bucket;
}

void Shard::halve_lists() noexcept {
    // Destinations precede the next unread pair. Preserve recency within
    // each list and put the higher old count first when two lists merge.
    occupied = 0;
    for (Index b = 0; b < frequencies / 2; ++b) {
        const List low = lists[2 * b];
        List merged = lists[2 * b + 1];
        if (merged.front == none) {
            merged = low;
        } else if (low.front != none) {
            slots[merged.back].next = low.front;
            slots[low.front].prev = merged.back;
            merged.back = low.back;
        }
        lists[b] = merged;
        if (merged.front != none) occupied |= std::uint64_t{1} << b;
    }
    std::fill(lists + frequencies / 2, lists + frequencies, List{});
}

Index Shard::frequency(const Slot& slot) const noexcept {
    const auto elapsed = epoch - slot.epoch;
    return elapsed >= 6 ? 0 : slot.bucket >> elapsed;
}

Index Shard::estimate(RowId id, Index increment) noexcept {
    Index minimum = 15;
    for (Index row = 0; row < 4; ++row) {
        const Index col = sketch_column(id, row, sketch_width);
        Word& word = sketch[row * (sketch_width / 16) + col / 16];
        auto elapsed = epoch - word.epoch;
        if (elapsed >= 4) {
            word.counts = 0;
        } else {
            while (elapsed != 0) {
                word.counts = (word.counts >> 1) & 0x7777777777777777ULL;
                --elapsed;
            }
        }
        word.epoch = epoch;
        const Index shift = 4 * (col % 16);
        Index count = static_cast<Index>((word.counts >> shift) & 15);
        if (increment && count != 15) {
            const Index delta = std::min(increment, 15 - count);
            word.counts += static_cast<std::uint64_t>(delta) << shift;
            count += delta;
        }
        minimum = std::min(minimum, count);
    }
    return minimum;
}

void Shard::record(RowId id, Index slot, std::size_t count) noexcept {
    // Consecutive accesses to one row have one recency effect per epoch.
    // Split at every boundary so a long run ages exactly like scalar calls.
    while (count) {
        if (samples == interval) {
            ++epoch;
            samples = 0;
            if (!sketch) halve_lists();
        }
        const auto run = std::min<std::uint64_t>(count, interval - samples);
        const auto delta = static_cast<Index>(std::min<std::uint64_t>(run, frequencies - 1));
        if (sketch) estimate(id, delta);
        if (slot != none) touch(slot, delta);
        samples += run;
        count -= static_cast<std::size_t>(run);
    }
}

void Shard::touch(Index i, Index count) noexcept {
    if (!sketch) {
        const Index f = frequency(slots[i]);
        unlink(i, f);
        push(i, std::min(f + count, frequencies - 1));
        return;
    }

    const Index old = slots[i].bucket;
    unlink(i, old);
    if (old == probation && protected_limit != 0) {
        if (protected_size == protected_limit) {
            const Index demoted = lists[protected_list].back;
            unlink(demoted, protected_list);
            push(demoted, probation);
        } else {
            ++protected_size;
        }
        push(i, protected_list);
    } else {
        push(i, old);
    }
}

Index Shard::acquire() noexcept {
    if (!sketch) {
        if (used < capacity) return used++;
        const Index bucket = static_cast<Index>(std::countr_zero(occupied));
        const Index victim = lists[bucket].back;
        if (slots[victim].pins.load(std::memory_order_acquire)) return none;
        unlink(victim, bucket);
        erase(victim);
        return victim;
    }

    if (used < window_limit) return used++;
    const Index candidate = lists[window].back;
    if (used < capacity) {
        unlink(candidate, window);
        push(candidate, probation);
        return used++;
    }

    // Always leave room for at least one probationary row in a nonempty main.
    const Index incumbent = lists[probation].back;
    const bool promote = incumbent != none &&
        estimate(slots[candidate].id, 0) > estimate(slots[incumbent].id, 0);
    const Index victim = promote ? incumbent : candidate;
    if (slots[victim].pins.load(std::memory_order_acquire)) return none;
    unlink(candidate, window);
    if (promote) {
        unlink(incumbent, probation);
        push(candidate, probation);
    }
    erase(victim);
    return victim;
}

void Shard::admit(Index i) noexcept {
    push(i, sketch ? window : 1);
}

} // namespace ngram::detail
