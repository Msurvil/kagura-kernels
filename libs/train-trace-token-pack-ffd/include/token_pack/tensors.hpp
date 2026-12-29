#pragma once

#include "token_pack/packing.hpp"

namespace token_pack {

struct Tensors {
    std::vector<std::int32_t> input_ids;
    std::vector<std::int32_t> position_ids;
    // Local segment ordinals in this bin. Padding has ID -1.
    std::vector<std::int32_t> doc_ids;
    std::vector<std::uint8_t> loss_mask;
    // Prefix sums over real segments, starting at zero and excluding padding.
    std::vector<std::int32_t> cu_seqlens;

    void reserve(std::uint32_t max_seq_len);

    [[nodiscard]] bool attention_allowed(std::size_t query, std::size_t key,
                                         bool causal = true) const noexcept {
        return query < doc_ids.size() && key < doc_ids.size() &&
               (!causal || key <= query) && doc_ids[query] >= 0 &&
               doc_ids[query] == doc_ids[key];
    }

    // For shifted labels, use the logit at query to predict query + 1 only
    // when the target is supervised and both tokens belong to one segment.
    [[nodiscard]] bool next_token_loss_enabled(std::size_t query) const noexcept {
        return query < loss_mask.size() && query + 1 < loss_mask.size() &&
               loss_mask[query + 1] != 0 && attention_allowed(query + 1, query);
    }
};

} // namespace token_pack
