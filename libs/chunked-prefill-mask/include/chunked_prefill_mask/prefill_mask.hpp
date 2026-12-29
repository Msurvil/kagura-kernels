// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace chunked_prefill_mask {

// Optional document label change at a sequence-local key position.
struct DocumentStart {
    std::int32_t position;
    std::int32_t doc_id;
};

struct Sequence {
    std::int32_t cached_len{};
    std::int32_t chunk_len{};
    std::int32_t doc_id{};
    std::int32_t prefix_bidirectional_len{}; // Sequence-relative, clipped to available keys.
    std::int32_t sliding_window{};           // Left window including self, 0 = unlimited.
    std::span<const std::int32_t> block_table{};
    std::span<const DocumentStart> document_starts{}; // Increasing positions in (0, K_i).
};

struct TileShape {
    std::size_t rows{64};
    std::size_t cols{64};
};

struct Batch {
    std::span<const Sequence> sequences;
    std::int32_t page_size;
    TileShape shape{};
};

enum class TileKind : std::uint8_t {
    SKIP_ALL_MASKED,
    FULL_UNMASKED,
    PARTIAL_MASKED
};

struct Tile {
    TileKind kind;
    std::size_t word_offset; // Only used for PARTIAL_MASKED.
};

struct Layout {
    std::size_t cu_size{}; // Number of entries in each cumulative length array.
    std::size_t total_q{};
    std::size_t total_k{};
    std::size_t tile_rows{};
    std::size_t tile_cols{};
    std::size_t tile_count{};
    std::size_t words_per_tile{};
    std::size_t partial_tiles{};
    std::size_t mask_words{};
};

struct Buffers {
    std::span<std::int32_t> cu_seqlens_q; // cu_size
    std::span<std::int32_t> cu_seqlens_k; // cu_size
    std::span<std::int32_t> position_ids; // total_q
    std::span<std::int64_t> slot_mapping; // total_q
    std::span<Tile> tiles;                // tile_count, row-major on the packed Q x K grid
    std::span<std::uint64_t> mask_words;  // mask_words, bit r * shape.cols + c, LSB first
};

enum class Status {
    ok,
    invalid_argument,
    invalid_block_table,
    overflow,
    insufficient_storage
};

struct Result {
    Status status;
    Layout layout; // Exact on ok or insufficient_storage.
};

// Both operations validate the batch and perform no heap allocation.
[[nodiscard]] Result measure(Batch batch) noexcept;

// A separate measure call is optional. Inputs and outputs must not overlap.
// On any error, all buffers remain unchanged. Excess capacity is never written.
[[nodiscard]] Result build(Batch batch, Buffers buffers) noexcept;

} // namespace chunked_prefill_mask
