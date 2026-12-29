#include "token_pack/tensors.hpp"
#include "validation.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace token_pack {

void Tensors::reserve(std::uint32_t max_seq_len) {
    detail::check_context(max_seq_len);
    input_ids.reserve(max_seq_len);
    position_ids.reserve(max_seq_len);
    doc_ids.reserve(max_seq_len);
    loss_mask.reserve(max_seq_len);
    cu_seqlens.reserve(max_seq_len + 1);
}

void Packer::emit_bin(std::size_t index, std::span<const Example> examples,
                      Tensors& out, std::int32_t pad_id) const {
    const auto parts = bin(index);
    if (examples.size() != stats_.example_count) {
        throw std::invalid_argument("source count differs from packing plan");
    }
    // Validate only this bin, even when several bins use the same source.
    for (const auto& part : parts) {
        const auto& source = examples[part.source_index];
        if (detail::example_length(source) != part.source_length) {
            throw std::invalid_argument("source length differs from packing plan");
        }
        detail::check_mask(source.loss_mask.subspan(part.source_offset, part.length));
    }

    out.input_ids.resize(context_);
    out.position_ids.resize(context_);
    out.doc_ids.resize(context_);
    out.loss_mask.resize(context_);
    out.cu_seqlens.resize(parts.size() + 1);
    out.cu_seqlens[0] = 0;
    std::uint32_t cursor = 0;
    std::int32_t doc = 0;
    for (const auto& part : parts) {
        const auto& source = examples[part.source_index];
        std::copy_n(source.input_ids.data() + part.source_offset, part.length,
                    out.input_ids.data() + cursor);
        std::copy_n(source.loss_mask.data() + part.source_offset, part.length,
                    out.loss_mask.data() + cursor);
        std::iota(out.position_ids.data() + cursor, out.position_ids.data() + cursor + part.length, 0);
        std::fill_n(out.doc_ids.data() + cursor, part.length, doc);
        cursor += part.length;
        ++doc;
        out.cu_seqlens[static_cast<std::size_t>(doc)] = static_cast<std::int32_t>(cursor);
    }

    const auto padding = context_ - cursor;
    std::fill_n(out.input_ids.data() + cursor, padding, pad_id);
    std::fill_n(out.position_ids.data() + cursor, padding, 0);
    std::fill_n(out.doc_ids.data() + cursor, padding, -1);
    std::fill_n(out.loss_mask.data() + cursor, padding, 0);
}

} // namespace token_pack
