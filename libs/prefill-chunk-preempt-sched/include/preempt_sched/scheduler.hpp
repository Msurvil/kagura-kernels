#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace preempt_sched {

using Time = std::chrono::microseconds;
using Tokens = std::uint32_t;

enum class State { QueuedPrefill, ChunkingPrefill, ActiveDecode, Completed };
enum class Work { Prefill, Decode };
enum class Policy { PrefillFirst, DecodeFirstFixedChunk, AdaptiveDualSlo };

struct Request {
    Time arrival{};
    Tokens prompt_tokens{};
    Tokens decode_tokens{};
    Time ttft_slo{};
    Time itl_slo{};

    bool operator==(const Request&) const = default;
};

class RequestState {
public:
    explicit RequestState(Request request);

    [[nodiscard]] const Request& request() const noexcept { return request_; }
    [[nodiscard]] State state() const noexcept;
    [[nodiscard]] Tokens prompt_remaining() const noexcept { return prompt_remaining_; }
    [[nodiscard]] Tokens decode_remaining() const noexcept { return decode_remaining_; }
    // Arrival until first service, then the end of the most recent operation.
    [[nodiscard]] Time ready_since() const noexcept { return ready_since_; }
    [[nodiscard]] Time ttft() const noexcept { return ttft_; }
    [[nodiscard]] Time max_itl() const noexcept { return max_itl_; }
    [[nodiscard]] bool met_slos() const noexcept;

    // Commit one operation at its actual completion time.
    void advance(Work work, Tokens tokens, Time end);
    bool operator==(const RequestState&) const = default;

private:
    Request request_;
    Tokens prompt_remaining_;
    Tokens decode_remaining_;
    Time ready_since_;
    Time ttft_{};
    Time max_itl_{};
};

struct SchedulerConfig {
    Tokens token_budget = 512;
    Time itl_budget{8'000};
    Time step_overhead{400};
    Time per_decode{80};
    Time per_prefill{20};
    Time ttft_guard{25'000};
    Time max_prefill_wait{50'000};
    Tokens fixed_chunk = 128;
};

struct Allocation {
    std::size_t request_index;
    Work work;
    Tokens tokens;

    bool operator==(const Allocation&) const = default;
};

struct StepPlan {
    std::span<const Allocation> allocations;
    Tokens decode_tokens{};
    Tokens prefill_tokens{};
    Time duration{};
};

class DualSloScheduler {
public:
    explicit DualSloScheduler(std::size_t max_requests, SchedulerConfig config = {},
                              Policy policy = Policy::AdaptiveDualSlo);

    // The span in the result borrows scheduler storage until the next plan.
    // Request indices refer to the input span, including any future arrivals.
    [[nodiscard]] StepPlan plan_next_step(Time now, std::span<const RequestState> requests);

private:
    SchedulerConfig config_;
    Policy policy_;
    std::vector<std::size_t> candidates_;
    std::vector<Allocation> selected_;
};

} // namespace preempt_sched
