// SPDX-License-Identifier: MIT
#pragma once

#include "avx_q6k_lmhead.hpp"

#include <algorithm>
#include <cmath>

namespace q6k::detail {

inline bool better(TopKEntry a, TopKEntry b) noexcept {
    if (a.logit > b.logit) return true;
    if (a.logit < b.logit) return false;
    // Keep a strict ordering even for NaNs produced by floating-point overflow.
    if (std::isnan(a.logit) != std::isnan(b.logit)) return std::isnan(b.logit);
    return a.token_id < b.token_id;
}

// Tokens arrive in ascending ID order. The root is the worst retained entry.
// Build the heap just once, as soon as the first k scores have arrived.
inline void select_chunk(std::span<TopKEntry> heap, std::span<const float> scores,
                         std::size_t first) noexcept {
    for (float score : scores) {
        const TopKEntry entry{static_cast<std::uint32_t>(first), score};
        if (first < heap.size()) {
            heap[first] = entry;
            if (first + 1 == heap.size()) {
                std::make_heap(heap.begin(), heap.end(), better);
            }
        } else if (better(entry, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), better);
            heap.back() = entry;
            std::push_heap(heap.begin(), heap.end(), better);
        }
        ++first;
    }
}

inline void finish_topk(std::span<TopKEntry> heap) noexcept {
    std::sort_heap(heap.begin(), heap.end(), better);
}

}  // namespace q6k::detail
