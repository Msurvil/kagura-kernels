#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace prefix_router {

using Token = std::uint32_t;
using RequestId = std::uint64_t;
using Milliseconds = std::uint64_t;

enum class Policy { FCFS, LPM, PrefixAwareFair };

struct Config {
    Policy policy = Policy::PrefixAwareFair;
    std::uint32_t max_requests = 64;       // Waiting and active combined
    std::uint32_t max_prompt_tokens = 1024;
    std::uint32_t kv_capacity_tokens = 4096;
    // Fair service requires a successful dispatch within each interval while
    // waiting, with room for at least min(waiting, guaranteed_batch_size).
    // max_wait_ms must cover a full queue at that guaranteed rate.
    Milliseconds max_wait_ms = 250;
    Milliseconds dispatch_interval_ms = 2;
    std::uint32_t guaranteed_batch_size = 1;
};

struct Request {
    RequestId id;
    std::span<const Token> tokens;
    std::uint8_t priority_tier = 0; // Larger values win simultaneous fair ties.
};

struct Score {
    std::uint32_t shared_prefix_tokens{}; // Resident or shared with another live request
    std::uint32_t kv_eviction_risk{};     // Higher means less demand for the last hit.
    Milliseconds wait_age_ms{};
    std::uint8_t priority_tier{};
    std::uint32_t resident_prefix_tokens{};
    bool operator==(const Score&) const = default;
};

struct Dispatch {
    RequestId id{};
    Score score{};
    std::uint32_t prefill_tokens{};       // Misses only
    bool oldest_first{};                  // Fair scheduler's deadline override
    bool operator==(const Dispatch&) const = default;
};

enum class Status {
    ok, full, duplicate_id, prompt_too_long, clock_regression,
    insufficient_batch, unknown_id, not_active, sequence_exhausted
};

struct BatchResult {
    Status status{};
    std::size_t count{};
};

struct Statistics {
    std::uint64_t admitted{};
    std::uint64_t dispatched{};
    std::uint64_t completed{};
    std::uint64_t prompt_tokens{};
    std::uint64_t reused_tokens{};
    std::uint64_t requests_with_hits{};
    std::uint64_t evicted_tokens{};
    std::uint64_t deadline_overrides{};
    std::uint64_t late_dispatches{};
    Milliseconds max_observed_wait_ms{};
    std::uint64_t prefix_steps{}; // Token visits in mutating operations, including evictions
    bool operator==(const Statistics&) const = default;
};

// Single owner. Serialize calls and supply nondecreasing logical timestamps.
// Construction reserves all memory. Request token spans need only survive enqueue.
class PrefixBatchRouter {
public:
    explicit PrefixBatchRouter(Config config = {});
    ~PrefixBatchRouter();
    PrefixBatchRouter(const PrefixBatchRouter&) = delete;
    PrefixBatchRouter& operator=(const PrefixBatchRouter&) = delete;

    [[nodiscard]] Status enqueue(Request request, Milliseconds now) noexcept;
    // An insufficient output span in fair mode returns insufficient_batch
    // without consuming requests. Other policies allow any output size.
    // Prefill is ordered within a batch. Each result immediately publishes its KV.
    [[nodiscard]] BatchResult dispatch(Milliseconds now, std::span<Dispatch> out) noexcept;
    [[nodiscard]] Status complete(RequestId id) noexcept;

    // Returns false for unknown, already dispatched or invalid-time queries.
    [[nodiscard]] bool score(RequestId id, Milliseconds now, Score& out) const noexcept;
    [[nodiscard]] std::size_t cached_prefix(std::span<const Token> tokens) const noexcept;
    [[nodiscard]] std::size_t waiting() const noexcept;
    [[nodiscard]] std::size_t active() const noexcept;
    [[nodiscard]] std::size_t resident_tokens() const noexcept;
    [[nodiscard]] const Statistics& statistics() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace prefix_router
