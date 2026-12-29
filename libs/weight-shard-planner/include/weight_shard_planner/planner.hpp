// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace weight_shard_planner {

using Bytes = std::uint64_t;

struct ModelSpec {
    std::uint32_t num_layers{};
    std::uint32_t hidden_dim{};
    std::uint32_t inter_dim{};  // per expert
    std::uint32_t n_q_heads{};
    std::uint32_t n_kv_heads{};
    std::uint32_t head_dim{};
    std::uint32_t vocab_size{};
    std::uint32_t num_experts{1};  // 1 = dense
    std::uint32_t top_k{1};
    double weight_bpw{16};  // effective bits per matrix element, to 0.001 bit
    std::uint32_t kv_bytes_per_elem{2};
    std::uint64_t max_context{};
    std::uint32_t block_k{1};  // quantization block length along matrix columns
};

struct Device {
    Bytes vram_bytes{};
    double bandwidth_gb_s{};      // decimal GB/s
    double interconnect_gb_s{};
};

struct DevicePool {
    std::vector<Device> devices;
    Bytes host_ram_bytes{};  // pinned host capacity
};

struct MemoryBudget {
    Bytes activation_bytes{};
    Bytes graph_bytes{};
    Bytes scratch_bytes{};
    std::uint64_t context_tokens{};  // 0 requests the model's max_context
};

enum class Error {
    none, invalid_model, invalid_pool, invalid_options, divisibility, overflow, out_of_memory,
    search_limit
};

template<class T>
struct Result {
    T value{};
    Error error{Error::none};
    std::string_view message{};
    [[nodiscard]] bool ok() const noexcept { return error == Error::none; }
};

struct ModelFootprint {
    Bytes embedding_bytes{};
    Bytes output_bytes{};  // includes final FP16 RMSNorm
    Bytes shared_bytes_per_layer{};  // attention, router (MoE only), two FP16 RMSNorms
    Bytes expert_bytes{};  // one layer's gate/up/down triple
    Bytes weight_bytes_per_layer{};
    Bytes total_model_bytes{};  // weights only
    Bytes kv_bytes_per_token_per_layer{};
    Bytes embedding_row_bytes{};  // one input token's lookup
};

[[nodiscard]] Result<ModelFootprint> model_footprint(const ModelSpec& model);

struct PipelineShard {
    std::uint32_t first_layer{};
    std::uint32_t layer_count{};
    Bytes weight_bytes{};
    Bytes kv_bytes{};
    Bytes reserved_bytes{};
};

struct PipelinePlan {
    std::vector<PipelineShard> shards;  // one per device, in pool order, including idle devices
};

[[nodiscard]] Result<PipelinePlan> plan_pipeline_split(
    const ModelSpec& model, const DevicePool& pool, MemoryBudget budget = {});

struct TensorPlan {
    Bytes weight_bytes_per_rank{};
    Bytes kv_bytes_per_token_per_rank{};
    Bytes kv_bytes_per_rank{};
    Bytes reserved_bytes_per_rank{};
    Bytes all_reduce_bytes_per_layer{};  // sent per rank per token, both FP16 ring reductions
    std::uint64_t max_supported_context{};  // also available on out_of_memory
};

// Uses the first tp devices. All matrices are packed independently on each rank.
[[nodiscard]] Result<TensorPlan> plan_tensor_parallel(
    const ModelSpec& model, const DevicePool& pool, std::uint32_t tp, MemoryBudget budget = {});

struct MoeOptions {
    Bytes vram_ceiling_bytes{std::numeric_limits<Bytes>::max()};  // per GPU, includes reservations
    Bytes nvme_bytes{};
    double host_bandwidth_gb_s{32};
    double nvme_bandwidth_gb_s{7};
    // Optional per-expert selection probabilities, shared across layers, summing to top_k.
    // Empty means uniform. Ties prefer the smaller expert ID.
    std::vector<double> selection_probabilities;
};

// Slot = popularity rank * num_layers + layer. Each slot holds one expert in one layer.
struct ExpertRange {
    std::uint64_t first_slot{};
    std::uint64_t count{};
    Bytes weight_bytes{};
};

struct GpuTier {
    PipelineShard backbone;  // excludes experts
    ExpertRange experts;
};

struct MoeTierPlan {
    std::vector<GpuTier> gpus;
    ExpertRange host;
    ExpertRange nvme;
    std::vector<std::uint32_t> expert_order;  // by decreasing probability, empty = identity
    double tokens_per_second{};  // optimistic bandwidth roofline for single-token decode
};

[[nodiscard]] Result<MoeTierPlan> plan_moe_tier_split(
    const ModelSpec& model, const DevicePool& pool, const MoeOptions& options = {},
    MemoryBudget budget = {});

}  // namespace weight_shard_planner
