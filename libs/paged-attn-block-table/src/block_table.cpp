// SPDX-License-Identifier: MIT
#include "paged_attn/block_table.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace paged_attn {
namespace {

TokenCount token_capacity(Config config) noexcept {
    return static_cast<TokenCount>(config.num_blocks) * config.block_size;
}

// Length has already been bounded by token_capacity.
std::size_t blocks_for(TokenCount length, std::uint32_t block_size) noexcept {
    return static_cast<std::size_t>((length + block_size - 1) / block_size);
}

std::size_t index_of(BlockId block) noexcept {
    return static_cast<std::size_t>(block);
}

// Only called with the table's own (validated) configuration.
bool valid(const Snapshot& state) {
    const auto config = state.config;
    if (state.sequences.size() != config.max_sequences ||
        state.refcounts.size() != config.num_blocks ||
        state.free_blocks.size() > config.num_blocks) {
        return false;
    }

    struct Usage {
        std::uint32_t references = 0;
        BlockId predecessor = -1;
        bool free = false;
    };
    std::vector<Usage> usage(config.num_blocks);
    for (BlockId block : state.free_blocks) {
        const auto i = index_of(block);
        if (i >= usage.size() || usage[i].free) {
            return false;
        }
        usage[i].free = true;
    }
    for (const auto& seq : state.sequences) {
        if ((!seq.active && seq.length != 0) || seq.length > token_capacity(config) ||
            seq.blocks.size() != blocks_for(seq.length, config.block_size)) {
            return false;
        }
        BlockId previous = -1;
        for (BlockId block : seq.blocks) {
            if (index_of(block) >= usage.size()) {
                return false;
            }
            auto& use = usage[index_of(block)];
            // Forks share prefixes. A unique predecessor (including the root
            // sentinel) also rules out any repeated block in a single row.
            if (use.free || (use.references != 0 && use.predecessor != previous)) {
                return false;
            }
            use.predecessor = previous;
            ++use.references;
            previous = block;
        }
    }
    for (std::size_t i = 0; i < usage.size(); ++i) {
        if (usage[i].references != state.refcounts[i] ||
            usage[i].free != (usage[i].references == 0)) {
            return false;
        }
    }
    return true;
}

} // namespace

BlockTable::BlockTable(Config config) : state_{config, {}, {}, {}} {
    if (config.num_blocks == 0 || config.num_blocks > std::numeric_limits<BlockId>::max() ||
        config.block_size == 0 || config.max_sequences == 0) {
        throw std::invalid_argument("expected positive dimensions and at most INT32_MAX blocks");
    }
    state_.sequences.resize(config.max_sequences);
    state_.refcounts.resize(config.num_blocks);
    state_.free_blocks.resize(config.num_blocks);
    std::iota(state_.free_blocks.rbegin(), state_.free_blocks.rend(), BlockId{0});
}

const Sequence* BlockTable::sequence(SeqId id) const noexcept {
    if (id >= state_.sequences.size() || !state_.sequences[id].active) {
        return nullptr;
    }
    return &state_.sequences[id];
}

BlockId BlockTable::allocate() noexcept {
    const BlockId block = state_.free_blocks.back();
    state_.free_blocks.pop_back();
    state_.refcounts[index_of(block)] = 1;
    return block;
}

void BlockTable::release(BlockId block) noexcept {
    if (--state_.refcounts[index_of(block)] == 0) {
        state_.free_blocks.push_back(block);
    }
}

Status BlockTable::create_seq(SeqId id) noexcept {
    if (id >= state_.sequences.size()) {
        return Status::invalid_seq;
    }
    auto& seq = state_.sequences[id];
    if (seq.active) {
        return Status::seq_in_use;
    }
    seq.active = true;
    return Status::ok;
}

AppendResult BlockTable::append_tokens(SeqId id, TokenCount count) {
    if (!sequence(id)) {
        return {Status::invalid_seq, std::nullopt};
    }
    auto& seq = state_.sequences[id];
    if (count == 0) {
        return {Status::ok, std::nullopt};
    }
    const auto cfg = config();
    if (count > token_capacity(cfg) - seq.length) {
        return {Status::out_of_blocks, std::nullopt};
    }
    const auto old_size = seq.blocks.size();
    const auto spare = static_cast<TokenCount>(old_size) * cfg.block_size - seq.length;
    const bool cow = spare != 0 && state_.refcounts[index_of(seq.blocks.back())] > 1;
    const auto extra = count > spare ? blocks_for(count - spare, cfg.block_size) : 0;
    if (extra + static_cast<std::size_t>(cow) > free_block_count()) {
        return {Status::out_of_blocks, std::nullopt};
    }

    // Do the only potentially throwing operation before changing pool ownership.
    seq.blocks.resize(old_size + extra);
    std::optional<CowCopyOp> copy;
    if (cow) {
        auto& tail = seq.blocks[old_size - 1];
        copy = CowCopyOp{tail, allocate()};
        release(tail);
        tail = copy->dst_phys;
    }
    for (auto i = old_size; i < seq.blocks.size(); ++i) {
        seq.blocks[i] = allocate();
    }
    seq.length += count;
    return {Status::ok, copy};
}

Status BlockTable::fork_seq(SeqId src, SeqId dst) {
    const auto* source = sequence(src);
    if (!source || dst >= state_.sequences.size()) {
        return Status::invalid_seq;
    }
    auto& target = state_.sequences[dst];
    if (target.active) {
        return Status::seq_in_use;
    }
    target.blocks = source->blocks;
    for (BlockId block : target.blocks) {
        ++state_.refcounts[index_of(block)];
    }
    target.length = source->length;
    target.active = true;
    return Status::ok;
}

Status BlockTable::truncate_seq(SeqId id, TokenCount new_len) noexcept {
    if (!sequence(id)) {
        return Status::invalid_seq;
    }
    auto& seq = state_.sequences[id];
    if (new_len > seq.length) {
        return Status::invalid_range;
    }
    const auto keep = blocks_for(new_len, config().block_size);
    while (seq.blocks.size() > keep) {
        release(seq.blocks.back());
        seq.blocks.pop_back();
    }
    seq.length = new_len;
    return Status::ok;
}

Status BlockTable::free_seq(SeqId id) noexcept {
    const auto status = truncate_seq(id, 0);
    if (status == Status::ok) {
        state_.sequences[id].active = false;
    }
    return status;
}

Status BlockTable::export_block_table_matrix(std::span<const SeqId> batch,
                                             std::size_t max_blocks,
                                             std::span<BlockId> output) const noexcept {
    if (!batch.empty() && max_blocks > output.size() / batch.size()) {
        return Status::buffer_too_small;
    }
    for (SeqId id : batch) {
        const auto* seq = sequence(id);
        if (!seq) {
            return Status::invalid_seq;
        }
        if (seq->blocks.size() > max_blocks) {
            return Status::buffer_too_small;
        }
    }
    for (SeqId id : batch) {
        const auto& blocks = state_.sequences[id].blocks;
        const auto row = output.first(max_blocks);
        auto end = std::copy(blocks.begin(), blocks.end(), row.begin());
        std::fill(end, row.end(), BlockId{-1});
        output = output.subspan(max_blocks);
    }
    return Status::ok;
}

Status BlockTable::export_slot_mapping(std::span<const TokenRange> ranges,
                                       std::span<std::int64_t> output) const noexcept {
    auto remaining = output.size();
    for (const auto& range : ranges) {
        const auto* seq = sequence(range.seq);
        if (!seq) {
            return Status::invalid_seq;
        }
        if (range.start > seq->length || range.count > seq->length - range.start) {
            return Status::invalid_range;
        }
        if (range.count > remaining) {
            return Status::buffer_too_small;
        }
        remaining -= static_cast<std::size_t>(range.count);
    }

    const auto size = config().block_size;
    for (auto range : ranges) {
        const auto& blocks = state_.sequences[range.seq].blocks;
        while (range.count > 0) {
            const auto offset = range.start % size;
            const auto block = blocks[static_cast<std::size_t>(range.start / size)];
            const auto first = static_cast<TokenCount>(block) * size + offset;
            const auto n = static_cast<std::size_t>(std::min(range.count, size - offset));
            auto slots = output.first(n);
            std::iota(slots.begin(), slots.end(), static_cast<std::int64_t>(first));
            output = output.subspan(n);
            range.start += n;
            range.count -= n;
        }
    }
    return Status::ok;
}

Status BlockTable::restore(const Snapshot& snapshot) {
    if (snapshot.config != config() || !valid(snapshot)) {
        return Status::invalid_snapshot;
    }
    auto replacement = snapshot;
    // Reserve the entire stack so future releases are allocation-free.
    replacement.free_blocks.reserve(config().num_blocks);
    std::swap(state_, replacement);
    return Status::ok;
}

bool BlockTable::verify_invariants() const {
    return state_.free_blocks.capacity() >= config().num_blocks && valid(state_);
}

} // namespace paged_attn
