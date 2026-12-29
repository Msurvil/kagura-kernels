#pragma once

#include <cstdint>

namespace prefill {

enum class Status {
    ok,
    invalid_config,
    arithmetic_overflow,
    insufficient_memory,
    output_too_small
};

enum class AttentionMode { flash_tiled, materialized };

// Supply aggregate live byte counts, including all concurrent heads and layers.
struct MemoryModel {
    std::uint64_t fixed_bytes = 0;
    std::uint64_t hidden_bytes_per_token = 0;
    std::uint64_t qkv_bytes_per_token = 0;
    std::uint64_t mlp_act_bytes_per_token = 0;
    std::uint64_t moe_dispatch_bytes_per_token = 0;
    std::uint64_t logits_tail_bytes_per_token = 0;

    AttentionMode attention = AttentionMode::flash_tiled;
    // Bytes per query token for flash, or per query/key pair for materialized.
    std::uint64_t attention_bytes = 0;
    std::uint64_t kv_page_tokens = 1;
    std::uint64_t kv_page_bytes = 0;
};

struct MemoryFootprint {
    std::uint64_t activation_bytes = 0;
    std::uint64_t attention_workspace_bytes = 0;
    std::uint64_t scratch_bytes = 0; // Activations plus attention workspace.
    std::uint64_t kv_growth_bytes = 0;
    std::uint64_t peak_bytes = 0; // Fixed bytes plus scratch and KV growth.
};

struct PeakEstimate {
    Status status = Status::ok;
    MemoryFootprint memory{};
};

// The pages covering context_len tokens have already been paid for.
[[nodiscard]] PeakEstimate estimate_peak(const MemoryModel& model, std::uint64_t context_len,
                                         std::uint64_t chunk_len) noexcept;

} // namespace prefill
