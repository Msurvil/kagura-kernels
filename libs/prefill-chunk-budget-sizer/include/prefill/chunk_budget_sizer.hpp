#pragma once

#include "prefill/memory_model.hpp"

#include <cstddef>
#include <limits>
#include <span>

namespace prefill {

inline constexpr std::uint64_t unlimited = (std::numeric_limits<std::uint64_t>::max)();

struct Budget {
    std::uint64_t free_vram_bytes = 0;
    std::uint64_t safety_margin_bytes = 0;
    std::uint64_t scratch_limit_bytes = unlimited;
    std::uint64_t kv_headroom_bytes = unlimited;
};

struct ChunkLimits {
    std::uint64_t min_chunk = 32; // A positive multiple of tile_align.
    std::uint64_t max_chunk = unlimited;
    std::uint64_t tile_align = 32;
};

struct InsufficientMemory {
    std::uint64_t required_tokens = 0;
    std::uint64_t vram_bytes = 0;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t kv_bytes = 0;
};

[[nodiscard]] constexpr double to_mib(std::uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / 1048576.0;
}

struct SolveResult {
    Status status = Status::ok;
    std::uint64_t chunk_tokens = 0;
    // On insufficient_memory this describes the failed minimum or final tail.
    MemoryFootprint memory{};
    InsufficientMemory shortfall{};
};

struct PlanResult {
    Status status = Status::ok;
    std::size_t chunk_count = 0;
    std::uint64_t planned_tokens = 0;
    InsufficientMemory shortfall{};
};

class ChunkBudgetSizer {
public:
    explicit constexpr ChunkBudgetSizer(MemoryModel model, ChunkLimits limits = {}) noexcept
        : model_(model), limits_(limits) {}

    // Largest aligned chunk. If fewer than min_chunk tokens remain, test that
    // exact final tail. A zero remainder needs no memory.
    [[nodiscard]] SolveResult solve(const Budget& budget, std::uint64_t context_len,
                                    std::uint64_t remaining_tokens = unlimited) const noexcept;

    // Writes into caller storage. On error only the reported prefix is valid.
    [[nodiscard]] PlanResult plan(Budget budget, std::uint64_t context_len,
                                  std::uint64_t prompt_len,
                                  std::span<std::uint64_t> chunks) const noexcept;

private:
    MemoryModel model_;
    ChunkLimits limits_;
};

} // namespace prefill
