// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace paged_attn {

using SeqId = std::uint32_t;
using BlockId = std::int32_t;
using TokenCount = std::uint64_t;

struct Config {
    std::uint32_t num_blocks;
    std::uint32_t block_size;
    std::uint32_t max_sequences;
    bool operator==(const Config&) const = default;
};

enum class Status {
    ok,
    invalid_seq,
    seq_in_use,
    invalid_range,
    out_of_blocks,
    buffer_too_small,
    invalid_snapshot,
};

struct CowCopyOp {
    BlockId src_phys;
    BlockId dst_phys;
    bool operator==(const CowCopyOp&) const = default;
};

struct AppendResult {
    Status status;
    // Copy the old block before writing any appended tokens or reusing the source.
    std::optional<CowCopyOp> copy;
};

struct TokenRange {
    SeqId seq;
    TokenCount start;
    TokenCount count;
};

struct Sequence {
    bool active = false;
    TokenCount length = 0;
    std::vector<BlockId> blocks;
    bool operator==(const Sequence&) const = default;
};

// A deep copy of the metadata. The free stack order determines future allocations.
struct Snapshot {
    Config config{};
    std::vector<Sequence> sequences;
    std::vector<std::uint32_t> refcounts;
    std::vector<BlockId> free_blocks;
    bool operator==(const Snapshot&) const = default;
};

// Caller-synchronized. Sequence IDs name slots in [0, max_sequences).
class BlockTable {
public:
    explicit BlockTable(Config config);
    BlockTable(const BlockTable&) = delete;
    BlockTable& operator=(const BlockTable&) = delete;

    [[nodiscard]] Config config() const noexcept { return state_.config; }
    [[nodiscard]] std::size_t free_block_count() const noexcept { return state_.free_blocks.size(); }
    // Returns nullptr for inactive or out-of-range IDs. Re-query after mutation.
    [[nodiscard]] const Sequence* sequence(SeqId id) const noexcept;
    [[nodiscard]] std::span<const std::uint32_t> refcounts() const noexcept {
        return state_.refcounts;
    }

    [[nodiscard]] Status create_seq(SeqId id) noexcept;
    [[nodiscard]] AppendResult append_tokens(SeqId id, TokenCount count);
    [[nodiscard]] Status fork_seq(SeqId src, SeqId dst);
    [[nodiscard]] Status truncate_seq(SeqId id, TokenCount new_len) noexcept;
    [[nodiscard]] Status free_seq(SeqId id) noexcept;

    // Row-major, padded with -1. On failure both exports leave output untouched.
    [[nodiscard]] Status export_block_table_matrix(std::span<const SeqId> batch,
                                                  std::size_t max_blocks,
                                                  std::span<BlockId> output) const noexcept;
    // Concatenate ranges in order. Each slot is physical_block * block_size + offset.
    [[nodiscard]] Status export_slot_mapping(std::span<const TokenRange> ranges,
                                            std::span<std::int64_t> output) const noexcept;

    [[nodiscard]] Snapshot checkpoint() const { return state_; }
    [[nodiscard]] Status restore(const Snapshot& snapshot);
    [[nodiscard]] bool verify_invariants() const;

private:
    [[nodiscard]] BlockId allocate() noexcept;
    void release(BlockId block) noexcept;
    Snapshot state_;
};

} // namespace paged_attn
