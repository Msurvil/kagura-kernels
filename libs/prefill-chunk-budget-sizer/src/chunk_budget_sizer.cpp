#include "prefill/chunk_budget_sizer.hpp"

#include "memory_math.hpp"

#include <algorithm>

namespace prefill {
namespace {

bool valid_limits(const ChunkLimits& limits) noexcept {
    return limits.tile_align != 0 && limits.min_chunk != 0 &&
           limits.min_chunk % limits.tile_align == 0 && limits.min_chunk <= limits.max_chunk;
}

std::uint64_t excess(std::uint64_t need, std::uint64_t available) noexcept {
    return need > available ? need - available : 0;
}

SolveResult check_chunk(const MemoryModel& model, const Budget& budget, std::uint64_t context,
                        std::uint64_t tokens) noexcept {
    const auto [status, memory] = estimate_peak(model, context, tokens);
    if (status != Status::ok) {
        return {status};
    }

    InsufficientMemory gap;
    // Subtract before adding so even a peak + margin larger than UINT64_MAX
    // has an exact deficit whenever that deficit is representable.
    if (budget.safety_margin_bytes <= budget.free_vram_bytes) {
        gap.vram_bytes = excess(memory.peak_bytes, budget.free_vram_bytes - budget.safety_margin_bytes);
    } else if (!detail::add(memory.peak_bytes, budget.safety_margin_bytes - budget.free_vram_bytes,
                            gap.vram_bytes)) {
        return {Status::arithmetic_overflow};
    }
    gap.scratch_bytes = excess(memory.scratch_bytes, budget.scratch_limit_bytes);
    gap.kv_bytes = excess(memory.kv_growth_bytes, budget.kv_headroom_bytes);
    if (gap.vram_bytes || gap.scratch_bytes || gap.kv_bytes) {
        gap.required_tokens = tokens;
        return {Status::insufficient_memory, 0, memory, gap};
    }
    return {Status::ok, tokens, memory, {}};
}

// A minimum wider than one tile can strand a greedy prefix. Find the least
// shortening that makes one more minimum fit AND advances past that prefix.
bool rebalance(const MemoryModel& model, const ChunkLimits& limits, Budget initial,
               std::uint64_t context, std::uint64_t prompt, std::span<std::uint64_t> chunks,
               std::uint64_t& planned, Budget& available) noexcept {
    const auto minimum = limits.min_chunk;
    const auto tile = limits.tile_align;
    const auto slack = planned - chunks.size() * minimum;
    auto high = (std::min)(slack, minimum - tile) / tile;
    if (high == 0) {
        return false;
    }

    const auto budget_at = [&](std::uint64_t offset) {
        // Every offset examined lies within the already affordable prefix.
        std::uint64_t spent = 0;
        detail::kv_growth(model, context, context + offset, spent);
        auto budget = initial;
        budget.free_vram_bytes -= spent;
        budget.kv_headroom_bytes -= spent;
        return budget;
    };
    const auto fits = [&](std::uint64_t tiles) {
        const auto start = planned - tiles * tile;
        return minimum <= prompt - start &&
               check_chunk(model, budget_at(start), context + start, minimum).status == Status::ok;
    };
    if (!fits(high)) {
        return false;
    }
    std::uint64_t low = 0;
    while (high - low > 1) {
        const auto mid = low + (high - low) / 2;
        if (fits(mid)) {
            high = mid;
        } else {
            low = mid;
        }
    }

    // Shorter chunks at earlier positions cannot increase scratch or total KV.
    auto reduction = high * tile;
    planned -= reduction;
    for (auto i = chunks.size(); reduction != 0; --i) {
        auto& chunk = chunks[i - 1];
        const auto take = (std::min)(chunk - minimum, reduction);
        chunk -= take;
        reduction -= take;
    }
    available = budget_at(planned);
    return true;
}

} // namespace

SolveResult ChunkBudgetSizer::solve(const Budget& budget, std::uint64_t context_len,
                                    std::uint64_t remaining_tokens) const noexcept {
    if (!detail::valid(model_) || !valid_limits(limits_)) {
        return {Status::invalid_config};
    }
    if (remaining_tokens == 0) {
        return {};
    }
    if (remaining_tokens < limits_.min_chunk) {
        return check_chunk(model_, budget, context_len, remaining_tokens);
    }

    const auto tile = limits_.tile_align;
    auto low = limits_.min_chunk / tile;
    auto high = (std::min)(limits_.max_chunk, remaining_tokens) / tile;
    const auto largest = check_chunk(model_, budget, context_len, high * tile);
    if (largest.status == Status::ok || low == high) {
        return largest;
    }
    --high;
    auto best = check_chunk(model_, budget, context_len, limits_.min_chunk);
    if (best.status != Status::ok) {
        return best;
    }

    // Search tile indices, keeping low feasible. The upper midpoint ensures
    // progress even with adjacent bounds and a full-width token limit.
    while (low < high) {
        const auto mid = high - (high - low) / 2;
        const auto candidate = check_chunk(model_, budget, context_len, mid * tile);
        if (candidate.status == Status::ok) {
            low = mid;
            best = candidate;
        } else {
            high = mid - 1;
        }
    }
    return best;
}

PlanResult ChunkBudgetSizer::plan(Budget budget, std::uint64_t context_len,
                                  std::uint64_t prompt_len,
                                  std::span<std::uint64_t> chunks) const noexcept {
    if (!detail::valid(model_) || !valid_limits(limits_)) {
        return {Status::invalid_config};
    }
    if (prompt_len > unlimited - context_len) {
        return {Status::arithmetic_overflow};
    }
    const auto initial = budget;
    PlanResult result;
    while (result.planned_tokens < prompt_len) {
        if (result.chunk_count == chunks.size()) {
            result.status = Status::output_too_small;
            return result;
        }
        const auto next = solve(budget, context_len + result.planned_tokens,
                                prompt_len - result.planned_tokens);
        if (next.status != Status::ok) {
            if (rebalance(model_, limits_, initial, context_len, prompt_len,
                          chunks.first(result.chunk_count), result.planned_tokens, budget)) {
                continue;
            }
            result.status = next.status;
            result.shortfall = next.shortfall;
            return result;
        }
        chunks[result.chunk_count++] = next.chunk_tokens;
        result.planned_tokens += next.chunk_tokens;
        budget.free_vram_bytes -= next.memory.kv_growth_bytes;
        budget.kv_headroom_bytes -= next.memory.kv_growth_bytes;
    }
    return result;
}

} // namespace prefill
