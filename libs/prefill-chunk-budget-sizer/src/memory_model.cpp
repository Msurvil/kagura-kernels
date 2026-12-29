#include "prefill/memory_model.hpp"

#include "memory_math.hpp"

namespace prefill {

PeakEstimate estimate_peak(const MemoryModel& model, std::uint64_t context_len,
                           std::uint64_t chunk_len) noexcept {
    if (!detail::valid(model)) {
        return {Status::invalid_config, {}};
    }
    MemoryFootprint memory;
    if (chunk_len == 0) {
        memory.peak_bytes = model.fixed_bytes;
        return {Status::ok, memory};
    }

    std::uint64_t end = 0;
    std::uint64_t per_token = model.hidden_bytes_per_token;
    if (!detail::add(context_len, chunk_len, end) ||
        !detail::add(per_token, model.qkv_bytes_per_token, per_token) ||
        !detail::add(per_token, model.mlp_act_bytes_per_token, per_token) ||
        !detail::add(per_token, model.moe_dispatch_bytes_per_token, per_token) ||
        !detail::add(per_token, model.logits_tail_bytes_per_token, per_token) ||
        !detail::multiply(per_token, chunk_len, memory.activation_bytes)) {
        return {Status::arithmetic_overflow, {}};
    }

    auto& workspace = memory.attention_workspace_bytes;
    if (!detail::multiply(chunk_len, model.attention_bytes, workspace) ||
        (model.attention == AttentionMode::materialized &&
         !detail::multiply(workspace, end, workspace)) ||
        !detail::add(memory.activation_bytes, workspace, memory.scratch_bytes) ||
        !detail::kv_growth(model, context_len, end, memory.kv_growth_bytes) ||
        !detail::add(model.fixed_bytes, memory.scratch_bytes, memory.peak_bytes) ||
        !detail::add(memory.peak_bytes, memory.kv_growth_bytes, memory.peak_bytes)) {
        return {Status::arithmetic_overflow, {}};
    }
    return {Status::ok, memory};
}

} // namespace prefill
