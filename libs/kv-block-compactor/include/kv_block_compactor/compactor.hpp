// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace kvbc {

using BlockId = std::size_t;
inline constexpr std::size_t unlimited = (std::numeric_limits<std::size_t>::max)();

struct BlockFlags {
    bool pinned{};
    bool immutable{};
    [[nodiscard]] bool reserved() const noexcept { return pinned || immutable; }
};

// Sequence and logical block IDs are zero-based indices. A reserved physical
// block stays allocated even if it has no references.
struct Pool {
    std::vector<BlockFlags> blocks;
    std::vector<std::vector<BlockId>> sequences;
};

struct FreeSpan {
    BlockId begin;
    std::size_t length;
    bool operator==(const FreeSpan&) const = default;
};

struct Analysis {
    std::vector<std::size_t> refcounts;
    std::vector<FreeSpan> free_spans;
    std::size_t live_blocks{}; // Distinct referenced blocks.
    std::size_t free_blocks{};
    std::optional<BlockId> high_watermark; // Last allocated index, including reservations.
    std::size_t reclaimable_tail_blocks{}; // Already free at the end of the pool.
    double fragmentation_ratio{}; // 1 - largest free span / total free, or 0 if full.
};

struct Copy {
    BlockId src, dst;
    bool operator==(const Copy&) const = default;
};

struct SwapViaScratch {
    BlockId a, b; // a -> scratch, b -> a, scratch -> b
    bool operator==(const SwapViaScratch&) const = default;
};

struct UpdateMapping {
    std::size_t seq, logical_idx;
    BlockId new_phys;
    bool operator==(const UpdateMapping&) const = default;
};

using Operation = std::variant<Copy, SwapViaScratch, UpdateMapping>;

// Execute operations in order with readers excluded. Publish a step as a unit.
struct Step {
    std::size_t copies{}; // Physical transfers. A swap costs three.
    std::vector<Operation> operations;
    bool operator==(const Step&) const = default;
};

struct Plan {
    std::vector<Step> steps;
    // Used only for cycles. N means an external addressable scratch block.
    // Keep it reserved until completion, including across step boundaries.
    std::optional<BlockId> scratch;
    [[nodiscard]] std::size_t copy_count() const noexcept;
    bool operator==(const Plan&) const = default;
};

struct Relocation {
    BlockId src, dst;
};

[[nodiscard]] Analysis analyze(const Pool& pool);

// Evacuate all IDs >= target_watermark. Leave every lower live block in place.
[[nodiscard]] Plan plan_compaction(const Pool& pool, BlockId target_watermark,
                                   std::size_t max_copies_per_step = unlimited);

// Simultaneous, injective physical placement. Omitted live blocks stay put.
[[nodiscard]] Plan plan_remap(const Pool& pool, std::span<const Relocation> moves,
                              std::size_t max_copies_per_step = unlimited);

// Prepare one logical block for writing. The caller writes after applying the
// plan. A private mutable block needs no work. A pin prevents detachment.
[[nodiscard]] Plan plan_write(const Pool& pool, std::size_t seq, std::size_t logical_idx);

} // namespace kvbc
