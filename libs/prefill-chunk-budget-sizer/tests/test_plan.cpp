#include "check.hpp"

#include <prefill/chunk_budget_sizer.hpp>

#include <array>

int main() {
    using prefill::Status;
    std::array<std::uint64_t, 8> chunks{};
    const prefill::ChunkBudgetSizer scores(
        {.attention = prefill::AttentionMode::materialized, .attention_bytes = 1}, {2, 12, 2});
    const auto empty = scores.plan({}, 1, 0, {});
    CHECK(empty.status == Status::ok && empty.chunk_count == 0 && empty.planned_tokens == 0);
    const auto plan = scores.plan({64}, 0, 17, chunks);
    CHECK(plan.status == Status::ok && plan.chunk_count == 4 && plan.planned_tokens == 17);
    CHECK(chunks[0] == 8 && chunks[1] == 4 && chunks[2] == 4 && chunks[3] == 1);
    chunks.fill(99);
    const auto truncated = scores.plan({64}, 0, 17, std::span(chunks).first(2));
    CHECK(truncated.status == Status::output_too_small);
    CHECK(truncated.chunk_count == 2 && truncated.planned_tokens == 12);
    CHECK(chunks[0] == 8 && chunks[1] == 4 && chunks[2] == 99);

    const prefill::ChunkBudgetSizer paged(
        {.hidden_bytes_per_token = 1, .kv_page_tokens = 4, .kv_page_bytes = 4}, {2, 8, 2});
    const auto exact = paged.plan({16}, 0, 12, chunks);
    CHECK(exact.status == Status::ok && exact.chunk_count == 2);
    CHECK(chunks[0] == 8 && chunks[1] == 4);
    const auto vram = paged.plan({16}, 0, 16, chunks);
    CHECK(vram.status == Status::insufficient_memory && vram.planned_tokens == 12);
    CHECK(vram.shortfall.vram_bytes == 2 && vram.shortfall.required_tokens == 2);
    const auto kv = paged.plan({100, 0, 100, 12}, 0, 13, chunks);
    CHECK(kv.status == Status::insufficient_memory && kv.planned_tokens == 12);
    CHECK(kv.shortfall.kv_bytes == 4 && kv.shortfall.required_tokens == 1);

    // Six tokens fit first but leave no room for the next four. Reducing
    // the first chunk also refunds an entire page to the budget.
    const prefill::ChunkBudgetSizer wider(
        {.attention = prefill::AttentionMode::materialized, .attention_bytes = 1,
         .kv_page_tokens = 4, .kv_page_bytes = 5}, {4, 6, 2});
    const prefill::Budget budget{46, 0, 46, 15};
    CHECK(wider.solve(budget, 0, 10).chunk_tokens == 6);
    const auto adjusted = wider.plan(budget, 0, 10, chunks);
    CHECK(adjusted.status == Status::ok && adjusted.planned_tokens == 10);
    CHECK(adjusted.chunk_count == 3 && chunks[0] == 4 && chunks[1] == 4 && chunks[2] == 2);
}
