#include "prefill/grouper.hpp"

#include <array>
#include <cstring>

namespace prefill {

GroupResult group(Shape shape, std::span<const std::uint16_t> expert_ids,
                  std::span<const float> weights, BucketStorage out) noexcept {
    if (!shape.valid()) {
        return {Status::invalid_shape, {}};
    }
    const auto n = shape.routes();
    if (expert_ids.size() < n || weights.size() < n ||
        out.expert_offsets.size() < shape.experts + 1 || out.token_indices.size() < n ||
        out.gate_weights.size() < n || out.slot_ranks.size() < n) {
        return {Status::insufficient_storage, {}};
    }

    // Pass one. Reuse the counts as per-expert write cursors after the scan.
    std::array<std::uint32_t, max_experts> cursor{};
    std::size_t active = 0;
    for (const auto id : expert_ids.first(n)) {
        if (id >= shape.experts) {
            return {Status::invalid_expert, {}};
        }
        active += cursor[id]++ == 0;
    }
    if (out.active_experts.size() < active) {
        return {Status::insufficient_storage, {}};
    }

    std::uint32_t offset = 0;
    active = 0;
    for (std::uint16_t e = 0; e < shape.experts; ++e) {
        const auto count = cursor[e];
        if (count != 0) {
            out.active_experts[active++] = e;
        }
        out.expert_offsets[e] = cursor[e] = offset;
        offset += count;
    }
    out.expert_offsets[shape.experts] = offset;

    // Pass two. Increasing input positions give a stable permutation even
    // when multiple slots of a token select the same expert.
    std::size_t route = 0;
    for (std::uint16_t t = 0; t < shape.tokens; ++t) {
        for (std::uint32_t rank = 0; rank < shape.top_k; ++rank, ++route) {
            const auto dst = cursor[expert_ids[route]]++;
            out.token_indices[dst] = t;
            std::memcpy(&out.gate_weights[dst], &weights[route], sizeof(float));
            out.slot_ranks[dst] = static_cast<std::uint8_t>(rank);
        }
    }
    return {Status::ok, {shape, out.expert_offsets.first(shape.experts + 1),
                         out.active_experts.first(active), out.token_indices.first(n),
                         out.gate_weights.first(n), out.slot_ranks.first(n)}};
}

} // namespace prefill
