#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace draft_batch {

using Token = std::int32_t;
using SequenceId = std::uint32_t;
using Position = std::uint32_t;

inline constexpr std::size_t max_requests = 64;
inline constexpr std::size_t max_depth = 8;
inline constexpr std::size_t max_slots = max_requests * (max_depth + 1);
inline constexpr std::uint16_t certainty_bps = 10'000;

struct Request {
    SequenceId seq_id{};
    Position base_pos{};
    std::span<const Token> draft_tokens{};
    bool is_speculative{true};
    Token input_token{}; // Already committed, pending a KV write at base_pos.

    // Optional unconditional probabilities of accepting the entire prefix
    // through each draft, in basis points. Empty gives equal marginal scores.
    std::span<const std::uint16_t> prefix_bps{};
    std::uint16_t priority{1};
};

enum class Status {
    ok,
    invalid_request_count,
    invalid_depth,
    duplicate_sequence,
    invalid_forecast,
    insufficient_budget,
    position_overflow,
    empty_batch,
    invalid_flag_count,
    insufficient_output
};

struct DepthPlan {
    std::array<std::uint8_t, max_requests> depths{};
    std::size_t total_slots{};
};

class BatchDepthBudgeter {
public:
    // Reserve one input per request, then maximize priority-weighted expected
    // accepted drafts. Ties favor shorter prefixes, then earlier requests.
    // On failure the caller's plan is unchanged.
    [[nodiscard]] static Status plan(std::span<const Request> requests,
                                     std::size_t max_verify_tokens,
                                     DepthPlan& result) noexcept;
};

} // namespace draft_batch
