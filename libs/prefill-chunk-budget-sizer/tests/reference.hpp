#pragma once

#include "check.hpp"

#include <prefill/chunk_budget_sizer.hpp>

// Independent arithmetic for bounded test inputs. Count how many tokens spill
// past the unused slots in the existing page, then allocate whole new pages.
namespace reference {

inline std::uint64_t kv(const prefill::MemoryModel& m, std::uint64_t context, std::uint64_t length) {
    const auto slots = (m.kv_page_tokens - context % m.kv_page_tokens) % m.kv_page_tokens;
    if (length <= slots) {
        return 0;
    }
    return (1 + (length - slots - 1) / m.kv_page_tokens) * m.kv_page_bytes;
}

inline prefill::MemoryFootprint cost(const prefill::MemoryModel& m, std::uint64_t s, std::uint64_t c) {
    const auto activation = c * m.hidden_bytes_per_token + c * m.qkv_bytes_per_token +
                            c * m.mlp_act_bytes_per_token + c * m.moe_dispatch_bytes_per_token +
                            c * m.logits_tail_bytes_per_token;
    const auto cells = m.attention == prefill::AttentionMode::flash_tiled ? c : c * s + c * c;
    const auto attention = cells * m.attention_bytes;
    const auto growth = reference::kv(m, s, c);
    return {activation, attention, activation + attention, growth,
            m.fixed_bytes + growth + activation + attention};
}

inline bool fits(const prefill::MemoryModel& m, const prefill::Budget& b, std::uint64_t context,
                 std::uint64_t offset, std::uint64_t c) {
    const auto total_kv = reference::kv(m, context, offset + c);
    const auto scratch = reference::cost(m, context + offset, c).scratch_bytes;
    return total_kv <= b.kv_headroom_bytes && scratch <= b.scratch_limit_bytes &&
           total_kv + m.fixed_bytes + scratch + b.safety_margin_bytes <= b.free_vram_bytes;
}

inline void verify_solve(const prefill::MemoryModel& m, const prefill::ChunkLimits& limits,
                         const prefill::Budget& b, std::uint64_t s, std::uint64_t remaining,
                         const prefill::SolveResult& result) {
    std::uint64_t best = 0;
    if (remaining < limits.min_chunk) {
        if (reference::fits(m, b, s, 0, remaining)) {
            best = remaining;
        }
    } else {
        for (auto c = limits.min_chunk; c <= limits.max_chunk && c <= remaining; c += limits.tile_align) {
            if (reference::fits(m, b, s, 0, c)) {
                best = c;
            }
        }
    }
    CHECK(result.chunk_tokens == best);
    const auto failure = best == 0 && remaining != 0;
    CHECK(result.status == (failure ? prefill::Status::insufficient_memory : prefill::Status::ok));
    if (remaining == 0) {
        CHECK(result.memory.peak_bytes == 0);
        return;
    }
    auto probe = best;
    if (failure) {
        probe = remaining < limits.min_chunk ? remaining : limits.min_chunk;
        CHECK(result.shortfall.required_tokens == probe);
    }
    const auto expected = reference::cost(m, s, probe);
    CHECK(result.memory.activation_bytes == expected.activation_bytes);
    CHECK(result.memory.attention_workspace_bytes == expected.attention_workspace_bytes);
    CHECK(result.memory.scratch_bytes == expected.scratch_bytes);
    CHECK(result.memory.kv_growth_bytes == expected.kv_growth_bytes);
    CHECK(result.memory.peak_bytes == expected.peak_bytes);
}

inline std::uint64_t deficit(std::uint64_t required, std::uint64_t limit) {
    return required > limit ? required - limit : 0;
}

inline void verify_plan(const prefill::MemoryModel& m, const prefill::ChunkLimits& limits,
                        const prefill::Budget& b, std::uint64_t s, std::uint64_t prompt,
                        const prefill::PlanResult& result, std::span<const std::uint64_t> chunks) {
    CHECK(result.chunk_count <= chunks.size());
    std::uint64_t offset = 0;
    for (const auto c : chunks.first(result.chunk_count)) {
        CHECK(c > 0 && c <= limits.max_chunk && c <= prompt - offset);
        if (c < limits.min_chunk) {
            CHECK(c == prompt - offset);
        } else {
            CHECK(c % limits.tile_align == 0);
        }
        CHECK(reference::fits(m, b, s, offset, c));
        if (limits.min_chunk == limits.tile_align && c + limits.tile_align <= limits.max_chunk &&
            c + limits.tile_align <= prompt - offset) {
            CHECK(!reference::fits(m, b, s, offset, c + limits.tile_align));
        }
        offset += c;
    }
    CHECK(result.planned_tokens == offset);
    if (result.status == prefill::Status::ok) {
        CHECK(offset == prompt);
        return;
    }

    CHECK(result.status == prefill::Status::insufficient_memory && offset < prompt);
    const auto remaining = prompt - offset;
    const auto required = remaining < limits.min_chunk ? remaining : limits.min_chunk;
    CHECK(!reference::fits(m, b, s, offset, required));
    const auto scratch = reference::cost(m, s + offset, required).scratch_bytes;
    const auto pages = reference::kv(m, s, offset + required);
    const auto need = m.fixed_bytes + scratch + pages + b.safety_margin_bytes;
    CHECK(result.shortfall.required_tokens == required);
    CHECK(result.shortfall.vram_bytes == reference::deficit(need, b.free_vram_bytes));
    CHECK(result.shortfall.scratch_bytes == reference::deficit(scratch, b.scratch_limit_bytes));
    CHECK(result.shortfall.kv_bytes == reference::deficit(pages, b.kv_headroom_bytes));
}

} // namespace reference
