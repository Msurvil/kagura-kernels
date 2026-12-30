#include "traj_packer/quality.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <stdexcept>

namespace traj_packer {
namespace {

bool valid_turns(const Trajectory& trajectory) noexcept {
    std::uint32_t cursor = 0;
    bool saw_assistant = false;
    Role previous = Role::system;
    for (const auto& turn : trajectory.turns) {
        if (turn.begin != cursor || turn.end <= cursor || turn.end > trajectory.token_ids.size()) {
            return false;
        }
        switch (turn.role) {
        case Role::system:
            if (cursor != 0) return false;
            break;
        case Role::user:
            if (previous != Role::system && previous != Role::assistant) return false;
            break;
        case Role::assistant:
            if (previous != Role::user && previous != Role::tool) return false;
            saw_assistant = true;
            break;
        case Role::tool:
            if (previous != Role::assistant && previous != Role::tool) return false;
            break;
        default:
            return false;
        }
        cursor = turn.end;
        previous = turn.role;
    }
    return saw_assistant && previous != Role::user && cursor == trajectory.token_ids.size();
}

bool valid_code(const Trajectory& trajectory) noexcept {
    std::size_t owner = 0;
    std::uint32_t cursor = 0;
    for (const auto& block : trajectory.code_blocks) {
        if (block.begin < cursor || block.begin >= block.end) return false;
        while (owner < trajectory.turns.size() && trajectory.turns[owner].end <= block.begin) {
            ++owner;
        }
        if (owner == trajectory.turns.size()) return false;
        const auto& turn = trajectory.turns[owner];
        if (turn.role != Role::assistant || block.end > turn.end) return false;
        cursor = block.end;
    }
    return true;
}

struct Repeats {
    std::uint32_t duplicates = 0;
    std::uint32_t total = 0;
};

// Each occupied slot stores a one-based token offset. Compare the original
// four tokens on every hit so hash collisions can never change the score.
Repeats count_repeats(const Trajectory& trajectory) noexcept {
    constexpr std::uint32_t width = 4;
    std::array<std::uint16_t, 2 * max_context> offsets;
    const auto tokens = trajectory.token_ids;
    const auto slots = 2 * std::bit_ceil(static_cast<std::uint32_t>(tokens.size()));
    std::fill_n(offsets.begin(), slots, std::uint16_t{0});
    const auto mask = slots - 1;
    Repeats result;
    for (const auto& turn : trajectory.turns) {
        if (turn.role != Role::assistant) continue;
        for (auto start = turn.begin; start + width <= turn.end; ++start) {
            ++result.total;
            std::uint32_t hash = 0;
            for (std::uint32_t j = 0; j < width; ++j) {
                hash = (hash ^ tokens[start + j]) * 0x9e3779b1u;
            }
            auto slot = (hash ^ (hash >> 16)) & mask;
            while (offsets[slot] != 0) {
                const auto prior = offsets[slot] - 1;
                if (std::equal(tokens.data() + start, tokens.data() + start + width,
                               tokens.data() + prior)) {
                    ++result.duplicates;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if (offsets[slot] == 0) offsets[slot] = static_cast<std::uint16_t>(start + 1);
        }
    }
    return result;
}

} // namespace

Scorer::Scorer(Policy policy) : policy_(policy) {
    if (!supported_context(policy.context) || policy.min_tokens == 0 ||
        policy.min_tokens > policy.context || policy.min_pass_bp > full_score ||
        policy.max_repeat_bp > full_score) {
        throw std::invalid_argument("invalid trajectory quality policy");
    }
}

Score Scorer::evaluate(const Trajectory& trajectory) const noexcept {
    Score score;
    auto& mask = score.reasons;
    const auto length = trajectory.token_ids.size();
    if (length < policy_.min_tokens) mask = mask | Reason::too_short;
    else if (length > policy_.context) mask = mask | Reason::too_long;
    else score.length_bp = full_score;

    const bool turns_ok = valid_turns(trajectory);
    if (!turns_ok) mask = mask | Reason::bad_turns;
    if (trajectory.code_blocks.empty()) mask = mask | Reason::missing_code;
    else if (turns_ok && !valid_code(trajectory)) mask = mask | Reason::bad_code;
    else if (turns_ok) score.structure_bp = full_score;

    std::uint64_t passed = 0;
    std::uint64_t executed = 0;
    for (const auto outcome : trajectory.test_outcomes) {
        switch (outcome) {
        case Outcome::passed: ++passed; ++executed; break;
        case Outcome::failed: ++executed; break;
        case Outcome::skipped: break;
        default: mask = mask | Reason::bad_outcome; break;
        }
    }
    if (executed == 0) {
        mask = mask | Reason::no_tests;
    } else {
        score.verification_bp = static_cast<std::uint32_t>(passed * full_score / executed);
        if (score.verification_bp < policy_.min_pass_bp) mask = mask | Reason::low_pass_rate;
    }

    if (turns_ok && length <= policy_.context) {
        const auto [duplicates, total] = count_repeats(trajectory);
        const auto scaled = duplicates * full_score;
        score.repetition_bp = total == 0 ? 0 : scaled / total;
        // Enforce the exact upper bound, including fractional basis points.
        if (scaled > total * policy_.max_repeat_bp) mask = mask | Reason::repetition;
    }
    return score;
}

} // namespace traj_packer
