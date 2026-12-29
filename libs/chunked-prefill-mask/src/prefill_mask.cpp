// SPDX-License-Identifier: MIT
#include "chunked_prefill_mask/prefill_mask.hpp"

#include <algorithm>
#include <limits>

namespace chunked_prefill_mask {
namespace {

using std::size_t;
constexpr auto max_size = std::numeric_limits<size_t>::max();
constexpr auto max_length = std::numeric_limits<std::int32_t>::max();

constexpr size_t ceil_div(size_t n, size_t d) noexcept {
    return n / d + (n % d != 0);
}

Status validate(Batch batch, Layout& layout) noexcept {
    const auto [rows, cols] = batch.shape;
    if (batch.page_size <= 0 || rows == 0 || cols == 0) {
        return Status::invalid_argument;
    }
    if (rows > max_size / cols || batch.sequences.size() >= max_size / sizeof(std::int32_t)) {
        return Status::overflow;
    }
    layout.cu_size = batch.sequences.size() + 1;
    for (const auto& seq : batch.sequences) {
        if (seq.cached_len < 0 || seq.chunk_len < 0 || seq.prefix_bidirectional_len < 0 ||
            seq.sliding_window < 0) {
            return Status::invalid_argument;
        }
        const auto chunk = static_cast<size_t>(seq.chunk_len);
        const auto keys = static_cast<size_t>(seq.cached_len) + chunk;
        if (keys > static_cast<size_t>(max_length) - layout.total_k) {
            return Status::overflow;
        }
        layout.total_k += keys;
        layout.total_q += chunk;
        std::int32_t previous = 0;
        for (const auto& start : seq.document_starts) {
            if (start.position <= previous || static_cast<size_t>(start.position) >= keys) {
                return Status::invalid_argument;
            }
            previous = start.position;
        }
        const auto pages = ceil_div(keys, static_cast<size_t>(batch.page_size));
        if (seq.block_table.size() < pages) {
            return Status::invalid_block_table;
        }
        for (const auto id : seq.block_table.first(pages)) {
            if (id < 0) {
                return Status::invalid_block_table;
            }
        }
    }
    layout.tile_rows = ceil_div(layout.total_q, rows);
    layout.tile_cols = ceil_div(layout.total_k, cols);
    if (layout.total_q > max_size / sizeof(std::int64_t) ||
        (layout.tile_rows != 0 && layout.tile_cols > max_size / sizeof(Tile) / layout.tile_rows)) {
        return Status::overflow;
    }
    layout.tile_count = layout.tile_rows * layout.tile_cols;
    layout.words_per_tile = ceil_div(rows * cols, 64);
    return Status::ok;
}

// Consecutive queries in one document and one tile row. All key indices are packed.
struct Band {
    size_t row_in_tile;
    size_t count;
    size_t first_key; // Key corresponding to the first query (self).
    size_t doc_begin;
    size_t prefix_end;
    size_t window;

    size_t left(size_t key) const noexcept {
        if (window == 0 || key + 1 <= window) {
            return doc_begin;
        }
        return std::max(doc_begin, key + 1 - window);
    }
    size_t right(size_t key) const noexcept {
        return std::max(key + 1, prefix_end);
    }
};

// Tile columns [begin,end) are touched. Only [full_begin,full_end) are full.
struct Columns {
    size_t begin;
    size_t full_begin;
    size_t full_end;
    size_t end;
};

Columns classify(const Band& band, bool whole_row, size_t width, const Layout& layout) noexcept {
    // Both endpoints are monotone. Every interval contains self, so the union
    // has no holes. The intersection is empty across different documents.
    const auto first = band.first_key;
    const auto last = first + band.count - 1;
    const auto begin = band.left(first) / width;
    const auto end = ceil_div(band.right(last), width);
    if (whole_row) {
        const auto full_begin = ceil_div(band.left(last), width);
        const auto right = band.right(first);
        // The last tile column can be full even when narrower than width.
        const auto full_end = right == layout.total_k ? layout.tile_cols : right / width;
        if (full_begin < full_end) {
            return {begin, full_begin, full_end, end};
        }
    }
    return {begin, begin, begin, end};
}

template<class Visit>
void visit_bands(Batch batch, const Layout& layout, Visit visit) noexcept {
    const auto [rows, cols] = batch.shape;
    size_t q = 0;
    size_t k_base = 0;
    for (const auto& seq : batch.sequences) {
        const auto cached = static_cast<size_t>(seq.cached_len);
        const auto keys = cached + static_cast<size_t>(seq.chunk_len);
        size_t doc_begin = 0;
        const auto visit_document = [&](size_t doc_end) {
            const auto prefix = std::min(doc_end, static_cast<size_t>(seq.prefix_bidirectional_len));
            size_t pos = std::max(cached, doc_begin);
            while (pos < doc_end) {
                const auto row = q % rows;
                const auto count = std::min(doc_end - pos, rows - row);
                const Band band{row, count, k_base + pos, k_base + doc_begin,
                                k_base + prefix, static_cast<size_t>(seq.sliding_window)};
                const bool whole = row == 0 && (count == rows || q + count == layout.total_q);
                visit(band, (q / rows) * layout.tile_cols, classify(band, whole, cols, layout));
                pos += count;
                q += count;
            }
        };

        auto label = seq.doc_id;
        for (const auto& start : seq.document_starts) {
            if (start.doc_id != label) {
                visit_document(static_cast<size_t>(start.position));
                doc_begin = static_cast<size_t>(start.position);
                label = start.doc_id;
            }
        }
        visit_document(keys);
        k_base += keys;
    }
}

void write_metadata(Batch batch, Buffers out) noexcept {
    const auto page_size = static_cast<size_t>(batch.page_size);
    size_t q = 0;
    size_t k = 0;
    out.cu_seqlens_q[0] = 0;
    out.cu_seqlens_k[0] = 0;
    for (size_t i = 0; i < batch.sequences.size(); ++i) {
        const auto& seq = batch.sequences[i];
        auto pos = static_cast<size_t>(seq.cached_len);
        const auto keys = pos + static_cast<size_t>(seq.chunk_len);
        while (pos < keys) {
            const auto page = static_cast<std::int64_t>(seq.block_table[pos / page_size]);
            const auto offset = pos % page_size;
            const auto count = std::min(keys - pos, page_size - offset);
            auto slot = page * batch.page_size + static_cast<std::int64_t>(offset);
            for (size_t j = 0; j < count; ++j) {
                out.position_ids[q] = static_cast<std::int32_t>(pos++);
                out.slot_mapping[q++] = slot++;
            }
        }
        k += keys;
        out.cu_seqlens_q[i + 1] = static_cast<std::int32_t>(q);
        out.cu_seqlens_k[i + 1] = static_cast<std::int32_t>(k);
    }
}

void set_bits(std::span<std::uint64_t> words, size_t bit, size_t count) noexcept {
    while (count != 0) {
        const auto shift = bit % 64;
        const auto n = std::min(count, 64 - shift);
        words[bit / 64] |= (~std::uint64_t{0} >> (64 - n)) << shift;
        bit += n;
        count -= n;
    }
}

void write_tiles(Batch batch, const Layout& layout, Buffers out) noexcept {
    std::fill_n(out.tiles.begin(), layout.tile_count, Tile{TileKind::SKIP_ALL_MASKED, 0});
    std::fill_n(out.mask_words.begin(), layout.mask_words, std::uint64_t{0});
    size_t next_word = 0;
    const auto width = batch.shape.cols;
    visit_bands(batch, layout, [&](const Band& band, size_t base, Columns cols) {
        for (auto col = cols.begin; col < cols.end; ++col) {
            auto& tile = out.tiles[base + col];
            if (col >= cols.full_begin && col < cols.full_end) {
                tile = {TileKind::FULL_UNMASKED, 0};
                continue;
            }
            // Adjacent documents can contribute to the same partial tile.
            if (tile.kind == TileKind::SKIP_ALL_MASKED) {
                tile = {TileKind::PARTIAL_MASKED, next_word};
                next_word += layout.words_per_tile;
            }
            const auto words = out.mask_words.subspan(tile.word_offset, layout.words_per_tile);
            const auto left = col * width;
            const auto right = left + width;
            for (size_t r = 0; r < band.count; ++r) {
                const auto key = band.first_key + r;
                const auto lo = std::max(left, band.left(key));
                const auto hi = std::min(right, band.right(key));
                if (lo < hi) {
                    const auto bit = (band.row_in_tile + r) * width + (lo - left);
                    set_bits(words, bit, hi - lo);
                }
            }
        }
    });
}

} // namespace

Result measure(Batch batch) noexcept {
    Layout layout{};
    const auto status = validate(batch, layout);
    if (status != Status::ok) {
        return {status, {}};
    }

    size_t previous_end = 0;
    visit_bands(batch, layout, [&](const Band&, size_t base, Columns cols) {
        // Runs are ordered. Only a boundary column can repeat between runs.
        const auto begin = std::max(previous_end, base + cols.begin);
        previous_end = base + cols.end;
        layout.partial_tiles += previous_end - begin - (cols.full_end - cols.full_begin);
    });
    if (layout.partial_tiles > max_size / sizeof(std::uint64_t) / layout.words_per_tile) {
        return {Status::overflow, {}};
    }
    layout.mask_words = layout.partial_tiles * layout.words_per_tile;
    return {Status::ok, layout};
}

Result build(Batch batch, Buffers buffers) noexcept {
    const auto result = measure(batch);
    if (result.status != Status::ok) {
        return result;
    }
    const auto& layout = result.layout;
    if (buffers.cu_seqlens_q.size() < layout.cu_size || buffers.cu_seqlens_k.size() < layout.cu_size ||
        buffers.position_ids.size() < layout.total_q || buffers.slot_mapping.size() < layout.total_q ||
        buffers.tiles.size() < layout.tile_count || buffers.mask_words.size() < layout.mask_words) {
        return {Status::insufficient_storage, layout};
    }

    write_metadata(batch, buffers);
    write_tiles(batch, layout, buffers);
    return result;
}

} // namespace chunked_prefill_mask
