// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace cbs {

using RequestId = std::uint64_t;
using Tick = std::uint64_t;

enum class PreemptionMode { PREEMPT_RECOMPUTE, PREEMPT_SWAP };

struct Config {
    std::uint32_t total_kv_blocks;
    std::uint32_t block_size;
    std::uint32_t max_tokens_per_step;
    std::uint32_t max_active_seqs;
    PreemptionMode preemption = PreemptionMode::PREEMPT_RECOMPUTE;
};

struct Request {
    RequestId req_id;
    int priority; // Larger values run first. Ties use arrival time, then submission order.
    std::uint32_t prompt_tokens;
    std::uint32_t max_new_tokens;
    std::uint32_t cached_prefix_tokens = 0;
    Tick arrival_tick = 0;
};

enum class Admission { accepted, duplicate_id, invalid_request, exceeds_kv_capacity };

struct DecodeEntry {
    RequestId req_id;
    std::uint32_t output_index; // Zero-based, one output token per entry.
    std::uint32_t new_blocks;
};

struct PrefillChunk {
    RequestId req_id;
    std::uint64_t start_token; // Offset in the concatenated prompt and generated history.
    std::uint32_t token_count;
    std::uint32_t replay_tokens; // Leading tokens rebuilding previously computed KV.
    std::uint32_t new_blocks;
};

struct SwapTransfer {
    RequestId req_id;
    std::uint32_t blocks;
};

struct StepBatch {
    Tick tick;
    std::vector<DecodeEntry> decode_entries;
    std::vector<PrefillChunk> prefill_chunks;
    std::vector<RequestId> preempted_ids;
    std::uint32_t freed_blocks; // From preemptions, before the batch executes.
    std::vector<SwapTransfer> swap_outs;
    std::vector<SwapTransfer> swap_ins; // Restored blocks are included in new_blocks.
};

struct Progress {
    std::uint32_t prefilled_tokens; // Includes prefix credit, never rolls back.
    std::uint32_t generated_tokens;
    std::uint64_t context_tokens; // Rebuild cursor, may lag after recompute eviction.
    std::uint32_t kv_blocks; // Physical blocks, including any pending reservation.
    bool swapped;
};

struct Completion {
    RequestId req_id;
    Tick arrival_tick;
    Tick first_token_tick;
    Tick finish_tick;
    Tick max_itl_ticks;
    std::uint32_t output_tokens;
    std::uint64_t preemptions;
    std::uint64_t replayed_tokens;

    [[nodiscard]] Tick ttft_ticks() const { return first_token_tick - arrival_tick; }
    [[nodiscard]] double mean_itl_ticks() const;
};

struct StepResult {
    std::vector<Completion> completed;
    std::uint32_t freed_blocks; // From finished requests.
};

struct Telemetry {
    Tick steps = 0;
    std::uint64_t prefill_tokens = 0; // Includes replay, excludes cached prefixes.
    std::uint64_t decode_tokens = 0;
    std::uint64_t replayed_tokens = 0;
    std::uint64_t preemptions = 0;
    std::uint64_t completed_requests = 0;
    std::uint64_t ttft_samples = 0;
    std::uint64_t itl_samples = 0;
    Tick max_ttft_ticks = 0;
    Tick max_itl_ticks = 0;
    double total_ttft_ticks = 0;
    double total_itl_ticks = 0;
    double sum_rates = 0;
    double sum_squared_rates = 0;

    [[nodiscard]] double mean_ttft_ticks() const;
    [[nodiscard]] double mean_itl_ticks() const;
    [[nodiscard]] double output_tokens_per_tick() const;
    // Jain's index over completed requests' output tokens per tick since arrival.
    [[nodiscard]] double fairness() const;
};

// Single-owner, synchronous planner. One tick elapses per completed batch, even if idle.
class Scheduler {
public:
    explicit Scheduler(Config config);
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    [[nodiscard]] Admission submit(Request request);
    // Reserves KV immediately. The returned view lasts until the next plan_step.
    [[nodiscard]] const StepBatch& plan_step();
    // Commits all planned tokens. The returned view lasts until the next complete_step.
    const StepResult& complete_step();

    [[nodiscard]] Tick now() const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] std::size_t active_seqs() const;
    [[nodiscard]] std::uint32_t free_kv_blocks() const;
    [[nodiscard]] std::optional<Progress> progress(RequestId id) const;
    [[nodiscard]] const Telemetry& telemetry() const;
    [[nodiscard]] bool verify_invariants() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cbs
