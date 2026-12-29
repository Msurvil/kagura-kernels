#pragma once

#include "prefill_h2d/cost_model.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace prefill_h2d {

inline constexpr std::uint64_t page_bytes = 4096;

struct HostArena {
    std::uint64_t host_addr;
    std::uint64_t byte_len;
};

struct ExpertSlot {
    std::uint64_t slot_id;
    std::uint64_t host_addr;
    std::uint64_t byte_len;
    std::uint64_t dst_vram_offset;
};

struct PlanOptions {
    std::uint64_t max_gap_bytes{64 * 1024};
    std::uint64_t max_dma_chunk_bytes{8 * 1024 * 1024};
    // Absent: minimize DMA count, then bytes. Present: minimize time, then count.
    std::optional<DmaCostModel> cost_model{};
};

struct DmaOp {
    std::uint64_t host_addr;
    std::uint64_t byte_len;
    std::uint64_t staging_offset;

    bool operator==(const DmaOp&) const = default;
};

struct ScatterRemap {
    std::uint64_t slot_id;
    std::uint64_t dma_index;
    std::uint64_t src_offset;  // Relative to the start of this DMA.
    std::uint64_t byte_len;
    std::uint64_t dst_vram_offset;

    bool operator==(const ScatterRemap&) const = default;
};

enum class Status {
    ok,
    invalid_chunk_size,
    invalid_cost_model,
    address_overflow,
    empty_slot,
    outside_arena,
    overlapping_destinations,
    insufficient_workspace,
    insufficient_output
};

struct PlanResult {
    Status status{Status::ok};
    std::uint64_t dma_count{};
    std::uint64_t remap_count{};
    std::uint64_t requested_bytes{};
    std::uint64_t dma_bytes{};
    std::uint64_t gap_bytes{};  // Optional whole pages between required page runs.
    std::uint64_t effective_gap_bytes{};

    [[nodiscard]] explicit operator bool() const noexcept { return status == Status::ok; }
    bool operator==(const PlanResult&) const = default;
};

namespace detail {

struct Cost {
    std::uint64_t ops;
    std::uint64_t gap;
};

struct Run {
    std::uint64_t begin;
    std::uint64_t end;
    Cost best;
    std::size_t next;
};

}  // namespace detail

// Reserve one entry per input slot. Contents are internal and need no initialization.
struct WorkspaceEntry {
    ExpertSlot slot;
    detail::Run run;
};

// All spans must have disjoint storage. Addresses are arithmetic inputs only.
// Only complete arena pages can be read. Destination intervals must be disjoint.
// On insufficient_output the exact sizes are returned. No failure writes either output.
[[nodiscard]] PlanResult plan(HostArena arena, std::span<const ExpertSlot> slots,
                              const PlanOptions& options, std::span<WorkspaceEntry> workspace,
                              std::span<DmaOp> dma_ops,
                              std::span<ScatterRemap> scatter_remap) noexcept;

}  // namespace prefill_h2d
