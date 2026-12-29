#include "prefill_h2d/planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace prefill_h2d {
namespace {

using Work = std::span<WorkspaceEntry>;
using U64 = std::uint64_t;
constexpr U64 address_max = (std::numeric_limits<U64>::max)();

constexpr U64 page_floor(U64 address) noexcept {
    return address - address % page_bytes;
}

constexpr U64 chunks(U64 length, U64 cap) noexcept {
    return 1 + (length - 1) / cap;
}

// Sort just the slot fields. The run fields can still be uninitialized here.
// An iterative heap keeps the storage bound independent of the standard library.
template <class Key>
void sort_slots(Work work, Key key) noexcept {
    const auto sift_down = [&](std::size_t root, std::size_t size) {
        while (root < size / 2) {
            std::size_t child = 2 * root + 1;
            if (child + 1 < size && key(work[child].slot) < key(work[child + 1].slot)) {
                ++child;
            }
            if (!(key(work[root].slot) < key(work[child].slot))) {
                break;
            }
            std::swap(work[root].slot, work[child].slot);
            root = child;
        }
    };

    for (std::size_t i = work.size() / 2; i != 0; --i) {
        sift_down(i - 1, work.size());
    }
    for (std::size_t size = work.size(); size > 1; --size) {
        std::swap(work.front().slot, work[size - 1].slot);
        sift_down(0, size - 1);
    }
}

Status prepare(HostArena arena, std::span<const ExpertSlot> slots, Work work) noexcept {
    if (arena.byte_len > address_max - arena.host_addr) {
        return Status::address_overflow;
    }
    const U64 readable_end = page_floor(arena.host_addr + arena.byte_len);
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const ExpertSlot slot = slots[i];
        if (slot.byte_len == 0) {
            return Status::empty_slot;
        }
        if (slot.byte_len > address_max - slot.host_addr ||
            slot.byte_len > address_max - slot.dst_vram_offset) {
            return Status::address_overflow;
        }
        if (page_floor(slot.host_addr) < arena.host_addr ||
            slot.host_addr + slot.byte_len > readable_end) {
            return Status::outside_arena;
        }
        work[i].slot = slot;
    }

    sort_slots(work, [](const ExpertSlot& slot) { return slot.dst_vram_offset; });
    U64 last_end = 0;
    for (const auto& entry : work) {
        if (entry.slot.dst_vram_offset < last_end) {
            return Status::overlapping_destinations;
        }
        last_end = entry.slot.dst_vram_offset + entry.slot.byte_len;
    }

    // Destination starts are now known to be unique.
    sort_slots(work, [](const ExpertSlot& slot) {
        return std::pair{slot.host_addr, slot.dst_vram_offset};
    });
    return Status::ok;
}

// Fold overlapping and touching page envelopes, retaining every original slot.
std::size_t make_runs(Work work) noexcept {
    std::size_t count = 0;
    for (const auto& entry : work) {
        const auto& slot = entry.slot;
        const U64 begin = page_floor(slot.host_addr);
        const U64 end = page_floor(slot.host_addr + slot.byte_len - 1) + page_bytes;
        if (count != 0 && begin <= work[count - 1].run.end) {
            auto& previous = work[count - 1].run;
            previous.end = (std::max)(previous.end, end);
        } else {
            work[count++].run = {begin, end, {}, 0};
        }
    }
    return count;
}

bool better(detail::Cost candidate, detail::Cost current, double submit_bytes) noexcept {
    if (candidate.ops == current.ops) {
        return candidate.gap < current.gap;
    }
    const bool fewer = candidate.ops < current.ops;
    const auto low = fewer ? candidate : current;
    const auto high = fewer ? current : candidate;
    if (low.gap <= high.gap || submit_bytes >= 0x1p64) {
        return fewer;
    }

    // Differences are exact in binary64: at most 2^52 pages, gaps in whole pages.
    // A single rounding preserves the sign even at a near tie.
    const double saved = std::fma(static_cast<double>(high.ops - low.ops), submit_bytes,
                                  -static_cast<double>(low.gap - high.gap));
    return saved >= 0.0 ? fewer : !fewer;
}

// The first group of each suffix spans runs i..j. Its cheapest realization
// packs that interval into consecutive capped DMAs. Suffix j+1 is independent.
void optimize(Work runs, U64 cap, U64 gap_limit, double submit_bytes) noexcept {
    for (std::size_t pos = runs.size(); pos != 0; --pos) {
        const std::size_t i = pos - 1;
        auto& first = runs[i].run;
        U64 gap = 0;
        for (std::size_t j = i; j < runs.size(); ++j) {
            const auto& last = runs[j].run;
            if (j != i) {
                const U64 extra = last.begin - runs[j - 1].run.end;
                if (extra > gap_limit) {
                    break;
                }
                gap += extra;
            }
            const auto rest = j + 1 == runs.size() ? detail::Cost{} : runs[j + 1].run.best;
            const detail::Cost cost{chunks(last.end - first.begin, cap) + rest.ops,
                                    gap + rest.gap};
            if (j == i || better(cost, first.best, submit_bytes)) {
                first.best = cost;
                first.next = j + 1;
            }
        }
    }
}

PlanResult measure(Work work, std::size_t run_count, U64 cap, U64 gap_limit) noexcept {
    PlanResult result{};
    result.effective_gap_bytes = gap_limit;
    if (run_count == 0) {
        return result;
    }
    result.dma_count = work.front().run.best.ops;
    result.gap_bytes = work.front().run.best.gap;

    std::size_t s = 0;
    for (std::size_t i = 0; i < run_count; i = work[i].run.next) {
        const auto& first = work[i].run;
        const U64 end = work[first.next - 1].run.end;
        result.dma_bytes += end - first.begin;
        while (s < work.size() && work[s].slot.host_addr < end) {
            const auto& slot = work[s++].slot;
            const U64 offset = slot.host_addr - first.begin;
            result.requested_bytes += slot.byte_len;
            result.remap_count += 1 + (offset + slot.byte_len - 1) / cap - offset / cap;
        }
    }
    return result;
}

void emit(Work work, std::size_t run_count, U64 cap, std::span<DmaOp> ops,
          std::span<ScatterRemap> remaps) noexcept {
    std::size_t op = 0;
    std::size_t remap = 0;
    std::size_t s = 0;
    U64 staging = 0;
    for (std::size_t i = 0; i < run_count; i = work[i].run.next) {
        const auto& first = work[i].run;
        const U64 end = work[first.next - 1].run.end;
        const U64 base_op = op;
        for (U64 addr = first.begin; addr < end;) {
            const U64 len = (std::min)(end - addr, cap);
            ops[op++] = {addr, len, staging};
            addr += len;
            staging += len;
        }

        while (s < work.size() && work[s].slot.host_addr < end) {
            const auto& slot = work[s++].slot;
            const U64 offset = slot.host_addr - first.begin;
            U64 index = base_op + offset / cap;
            U64 src = offset % cap;
            U64 copied = 0;
            while (copied < slot.byte_len) {
                const U64 len = (std::min)(slot.byte_len - copied, cap - src);
                remaps[remap++] = {slot.slot_id, index++, src, len, slot.dst_vram_offset + copied};
                copied += len;
                src = 0;
            }
        }
    }
}

}  // namespace

PlanResult plan(HostArena arena, std::span<const ExpertSlot> slots,
                const PlanOptions& options, std::span<WorkspaceEntry> workspace,
                std::span<DmaOp> dma_ops, std::span<ScatterRemap> scatter_remap) noexcept {
    const U64 cap = page_floor(options.max_dma_chunk_bytes);
    if (cap == 0) {
        return {Status::invalid_chunk_size};
    }
    if (workspace.size() < slots.size()) {
        return {Status::insufficient_workspace};
    }
    U64 gap_limit = options.max_gap_bytes;
    double submit_bytes = 0x1p64;  // More than any possible gap, for count-first planning.
    if (options.cost_model) {
        if (!options.cost_model->valid()) {
            return {Status::invalid_cost_model};
        }
        submit_bytes = options.cost_model->submit_bytes();
        gap_limit = options.cost_model->optimal_gap_bytes(gap_limit);
    }
    gap_limit = page_floor(gap_limit);

    auto work = workspace.first(slots.size());
    const Status status = prepare(arena, slots, work);
    if (status != Status::ok) {
        return {status};
    }
    const std::size_t run_count = make_runs(work);
    optimize(work.first(run_count), cap, gap_limit, submit_bytes);
    auto result = measure(work, run_count, cap, gap_limit);
    if (result.dma_count > dma_ops.size() || result.remap_count > scatter_remap.size()) {
        result.status = Status::insufficient_output;
        return result;
    }
    emit(work, run_count, cap, dma_ops, scatter_remap);
    return result;
}

}  // namespace prefill_h2d
