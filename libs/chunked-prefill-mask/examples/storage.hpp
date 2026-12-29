// SPDX-License-Identifier: MIT
#pragma once

#include <chunked_prefill_mask/prefill_mask.hpp>

#include <vector>

namespace example {

// One possible owner. Allocate once and reuse its views across builds.
struct Storage {
    std::vector<std::int32_t> cu_q, cu_k, positions;
    std::vector<std::int64_t> slots;
    std::vector<chunked_prefill_mask::Tile> tiles;
    std::vector<std::uint64_t> words;

    explicit Storage(const chunked_prefill_mask::Layout& l)
        : cu_q(l.cu_size), cu_k(l.cu_size), positions(l.total_q), slots(l.total_q),
          tiles(l.tile_count), words(l.mask_words) {}

    chunked_prefill_mask::Buffers buffers() noexcept {
        return {cu_q, cu_k, positions, slots, tiles, words};
    }
};

} // namespace example
