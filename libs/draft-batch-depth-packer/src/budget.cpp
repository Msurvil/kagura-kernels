#include "draft_batch/budget.hpp"

#include <algorithm>
#include <limits>

namespace draft_batch {
namespace {

bool valid_forecast(const Request& request) noexcept {
    if (request.prefix_bps.empty()) {
        return true;
    }
    if (request.prefix_bps.size() != request.draft_tokens.size()) {
        return false;
    }
    auto previous = certainty_bps;
    for (const auto probability : request.prefix_bps) {
        if (probability > previous) {
            return false;
        }
        previous = probability;
    }
    return true;
}

void water_fill(std::size_t count, std::size_t remaining, DepthPlan& plan) noexcept {
    // With equal scores each round grants one more draft in input order.
    const auto limits = plan.depths;
    plan.depths.fill(0);
    for (std::uint8_t level = 1; level <= max_depth && remaining != 0; ++level) {
        for (std::size_t i = 0; i < count && remaining != 0; ++i) {
            if (limits[i] >= level) {
                plan.depths[i] = level;
                --remaining;
            }
        }
    }
}

struct Candidate {
    std::uint32_t score;
    std::uint8_t depth;
    std::uint8_t index;

    bool operator<(const Candidate& other) const noexcept {
        if (score != other.score) {
            return score < other.score;
        }
        return depth == other.depth ? index > other.index : depth > other.depth;
    }
};

Candidate candidate(const Request& request, std::uint8_t depth, std::uint8_t index) noexcept {
    const auto probability = request.prefix_bps.empty() ? certainty_bps : request.prefix_bps[depth];
    return {static_cast<std::uint32_t>(request.priority) * probability, depth, index};
}

void allocate_weighted(std::span<const Request> requests, std::size_t remaining,
                       DepthPlan& plan) noexcept {
    // Merge the nonincreasing marginal sequences. Only the next draft of
    // each request is eligible, so every selection preserves a prefix.
    std::array<Candidate, max_requests> candidates;
    auto end = candidates.begin();
    for (std::size_t i = 0; i < requests.size(); ++i) {
        if (plan.depths[i] != 0) {
            *end++ = candidate(requests[i], 0, static_cast<std::uint8_t>(i));
            plan.depths[i] = 0;
        }
    }
    std::make_heap(candidates.begin(), end);
    while (remaining != 0) {
        std::pop_heap(candidates.begin(), end);
        const auto index = (--end)->index;
        const auto depth = ++plan.depths[index];
        if (depth < requests[index].draft_tokens.size()) {
            *end++ = candidate(requests[index], depth, index);
            std::push_heap(candidates.begin(), end);
        }
        --remaining;
    }
}

} // namespace

Status BatchDepthBudgeter::plan(std::span<const Request> requests,
                                std::size_t max_verify_tokens, DepthPlan& result) noexcept {
    if (requests.empty() || requests.size() > max_requests) {
        return Status::invalid_request_count;
    }
    if (max_verify_tokens < requests.size()) {
        return Status::insufficient_budget;
    }

    DepthPlan next{};
    next.total_slots = requests.size();
    bool weighted = false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& request = requests[i];
        if (request.draft_tokens.size() > max_depth) {
            return Status::invalid_depth;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (requests[j].seq_id == request.seq_id) {
                return Status::duplicate_sequence;
            }
        }
        if (request.is_speculative) {
            if (!valid_forecast(request)) {
                return Status::invalid_forecast;
            }
            weighted |= !request.prefix_bps.empty() || request.priority != 1;
            next.depths[i] = static_cast<std::uint8_t>(request.draft_tokens.size());
            next.total_slots += next.depths[i];
        }
    }
    if (next.total_slots > max_verify_tokens) {
        const auto remaining = max_verify_tokens - requests.size();
        if (weighted && remaining != 0) {
            allocate_weighted(requests, remaining, next);
        } else {
            water_fill(requests.size(), remaining, next);
        }
        next.total_slots = max_verify_tokens;
    }

    // Check the largest possible next_pos, including the mandatory input.
    constexpr auto last = (std::numeric_limits<Position>::max)();
    for (std::size_t i = 0; i < requests.size(); ++i) {
        if (requests[i].base_pos > last - 1U - next.depths[i]) {
            return Status::position_overflow;
        }
    }
    result = next;
    return Status::ok;
}

} // namespace draft_batch
