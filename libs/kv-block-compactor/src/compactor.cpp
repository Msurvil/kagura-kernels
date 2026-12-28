// SPDX-License-Identifier: MIT
#include <kv_block_compactor/compactor.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace kvbc {
namespace {

constexpr BlockId none = unlimited;

std::vector<std::size_t> count_references(const Pool& pool, bool include_end_offset = false) {
    std::vector<std::size_t> counts(pool.blocks.size() + include_end_offset);
    for (const auto& sequence : pool.sequences) {
        for (const auto id : sequence) {
            if (id >= pool.blocks.size()) {
                throw std::invalid_argument("mapping outside the pool");
            }
            ++counts[id];
        }
    }
    return counts;
}

struct Alias {
    std::size_t seq, logical_idx;
};

// Store each block's aliases consecutively, without an allocation per block.
class References {
    std::vector<std::size_t> offsets;
    std::vector<Alias> entries;

public:
    explicit References(const Pool& pool) : offsets(count_references(pool, true)) {
        // Inclusive ends become start offsets as we fill from the back.
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        entries.resize(offsets.back());
        for (std::size_t s = pool.sequences.size(); s-- > 0;) {
            const auto& seq = pool.sequences[s];
            for (std::size_t i = seq.size(); i-- > 0;) {
                entries[--offsets[seq[i]]] = {s, i};
            }
        }
    }

    std::span<const Alias> operator[](BlockId id) const {
        return std::span<const Alias>(entries).subspan(offsets[id], offsets[id + 1] - offsets[id]);
    }

    std::size_t aliases_from(BlockId id) const {
        return entries.size() - offsets[id];
    }
};

void publish(Step& step, std::span<const Alias> aliases, BlockId dst) {
    for (const auto [seq, idx] : aliases) {
        step.operations.emplace_back(UpdateMapping{seq, idx, dst});
    }
}

class Schedule {
    Plan plan;
    std::size_t budget;

    Step& room(std::size_t copies) {
        if (plan.steps.empty() || budget - plan.steps.back().copies < copies) {
            plan.steps.emplace_back();
        }
        return plan.steps.back();
    }

public:
    explicit Schedule(std::size_t max_copies) : budget(max_copies) {
        if (budget == 0) {
            throw std::invalid_argument("copy budget must be positive");
        }
    }

    // For a single step, avoid repeatedly reallocating large operation arrays.
    void reserve_unlimited(std::size_t operations) {
        if (budget == unlimited && operations != 0) {
            plan.steps.emplace_back().operations.reserve(operations);
        }
    }

    void copy(BlockId src, BlockId dst, std::span<const Alias> aliases) {
        auto& step = room(1);
        ++step.copies;
        step.operations.emplace_back(Copy{src, dst});
        publish(step, aliases, dst);
    }

    // Each remaining component is a cycle. Walk against the arrows to fill
    // the hole left by saving the pivot. Consume each incoming edge once.
    void cycle(BlockId start, std::vector<BlockId>& pred, const References& refs,
               BlockId scratch) {
        plan.scratch = scratch;
        BlockId pivot = start;
        std::size_t length = 1;
        for (auto id = pred[start]; id != start; id = pred[id]) {
            ++length;
            if (refs[id].size() < refs[pivot].size()) {
                pivot = id;
            }
        }

        const bool split = length + 1 > budget;
        if (!split) {
            auto& step = room(length + 1);
            if (length == 2) {
                const BlockId other = pred[pivot];
                step.copies += 3;
                step.operations.emplace_back(SwapViaScratch{pivot, other});
                publish(step, refs[pivot], other);
                publish(step, refs[other], pivot);
                pred[pivot] = pred[other] = none;
                return;
            }
        }

        // Only a split cycle needs a temporary mapping. Choosing the least
        // shared pivot minimizes the number of such updates.
        copy(pivot, scratch, split ? refs[pivot] : std::span<const Alias>{});
        auto hole = pivot;
        for (;;) {
            const auto src = std::exchange(pred[hole], none);
            if (src == pivot) {
                copy(scratch, hole, refs[pivot]);
                return;
            }
            copy(src, hole, refs[src]);
            hole = src;
        }
    }

    Plan finish() && { return std::move(plan); }
};

} // namespace

std::size_t Plan::copy_count() const noexcept {
    std::size_t total = 0;
    for (const auto& step : steps) {
        total += step.copies;
    }
    return total;
}

Analysis analyze(const Pool& pool) {
    Analysis result;
    result.refcounts = count_references(pool);
    std::size_t longest = 0;
    for (BlockId id = 0; id < pool.blocks.size(); ++id) {
        const bool live = result.refcounts[id] != 0;
        if (live || pool.blocks[id].reserved()) {
            result.live_blocks += live;
            result.high_watermark = id;
            continue;
        }
        ++result.free_blocks;
        if (result.free_spans.empty() ||
            result.free_spans.back().begin + result.free_spans.back().length != id) {
            result.free_spans.push_back({id, 0});
        }
        longest = std::max(longest, ++result.free_spans.back().length);
    }
    const auto end = result.high_watermark ? *result.high_watermark + 1 : 0;
    result.reclaimable_tail_blocks = pool.blocks.size() - end;
    if (result.free_blocks != 0) {
        result.fragmentation_ratio =
            1.0 - static_cast<double>(longest) / static_cast<double>(result.free_blocks);
    }
    return result;
}

Plan plan_compaction(const Pool& pool, BlockId target_watermark,
                     std::size_t max_copies_per_step) {
    Schedule schedule(max_copies_per_step);
    if (target_watermark > pool.blocks.size()) {
        throw std::invalid_argument("watermark outside the pool");
    }
    const References refs(pool);
    const auto aliases = refs.aliases_from(target_watermark);
    schedule.reserve_unlimited(aliases + std::min(aliases, pool.blocks.size() - target_watermark));
    BlockId dst = 0;
    for (BlockId src = pool.blocks.size(); src-- > target_watermark;) {
        if (pool.blocks[src].reserved()) {
            throw std::runtime_error("reserved block in the requested tail");
        }
        if (refs[src].empty()) {
            continue;
        }
        while (dst < target_watermark && (pool.blocks[dst].reserved() || !refs[dst].empty())) {
            ++dst;
        }
        if (dst == target_watermark) {
            throw std::runtime_error("not enough space below the watermark");
        }
        schedule.copy(src, dst++, refs[src]);
    }
    return std::move(schedule).finish();
}

Plan plan_remap(const Pool& pool, std::span<const Relocation> moves,
                std::size_t max_copies_per_step) {
    Schedule schedule(max_copies_per_step);
    const References refs(pool);
    const auto n = pool.blocks.size();
    std::vector<BlockId> pred(n, none);
    std::vector<bool> moving(n);
    std::size_t edges = 0, updates = 0;
    for (const auto [src, dst] : moves) {
        if (src >= n || dst >= n || refs[src].empty()) {
            throw std::invalid_argument("invalid relocation endpoint or unreferenced source");
        }
        if (moving[src] || pred[dst] != none) {
            throw std::invalid_argument("duplicate relocation source or destination");
        }
        if (src != dst && (pool.blocks[src].reserved() || pool.blocks[dst].reserved())) {
            throw std::invalid_argument("cannot move or overwrite a reserved block");
        }
        if (src != dst) {
            ++edges;
            updates += refs[src].size();
        }
        moving[src] = true;
        pred[dst] = src;
    }

    // A two-cycle is one swap operation. Only longer cycles add a copy op.
    schedule.reserve_unlimited(updates + edges + edges / 3);

    // Injectivity makes the graph a disjoint union of paths and cycles.
    // Drain paths from their free sinks; a vacated root can serve as scratch.
    BlockId scratch = n;
    for (BlockId id = 0; id < n; ++id) {
        if (!refs[id].empty()) {
            if (pred[id] == id) {
                pred[id] = none;
            } else if (pred[id] != none && !moving[id]) {
                throw std::invalid_argument("destination occupied by a stationary block");
            }
            continue;
        }
        if (pool.blocks[id].reserved()) {
            continue;
        }
        auto hole = id;
        while (pred[hole] != none) {
            const auto src = std::exchange(pred[hole], none);
            schedule.copy(src, hole, refs[src]);
            hole = src;
        }
        scratch = std::min(scratch, hole);
    }
    for (BlockId id = 0; id < n; ++id) {
        if (pred[id] != none) {
            schedule.cycle(id, pred, refs, scratch);
        }
    }
    return std::move(schedule).finish();
}

Plan plan_write(const Pool& pool, std::size_t seq, std::size_t logical_idx) {
    if (seq >= pool.sequences.size() || logical_idx >= pool.sequences[seq].size()) {
        throw std::invalid_argument("invalid logical block");
    }
    const auto counts = count_references(pool);
    const auto src = pool.sequences[seq][logical_idx];
    if (counts[src] == 1 && !pool.blocks[src].immutable) {
        return {};
    }
    if (pool.blocks[src].pinned) {
        throw std::runtime_error("cannot detach a pinned mapping");
    }
    for (BlockId dst = 0; dst < counts.size(); ++dst) {
        if (counts[dst] == 0 && !pool.blocks[dst].reserved()) {
            Schedule schedule(1);
            const Alias writer{seq, logical_idx};
            schedule.copy(src, dst, std::span{&writer, 1});
            return std::move(schedule).finish();
        }
    }
    throw std::runtime_error("no free block for copy-on-write");
}

} // namespace kvbc
