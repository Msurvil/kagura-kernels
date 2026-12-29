#include "check.hpp"

#include <prefill/chunk_budget_sizer.hpp>

int main() {
    using prefill::Status;
    prefill::MemoryModel model{.fixed_bytes = 100, .hidden_bytes_per_token = 3, .attention_bytes = 2};
    const prefill::ChunkBudgetSizer sizer(model, {32, 159, 32});
    prefill::Budget budget{.free_vram_bytes = 600, .safety_margin_bytes = 20};
    const auto exact = sizer.solve(budget, 7);
    CHECK(exact.status == Status::ok);
    CHECK(exact.chunk_tokens == 96);
    CHECK(exact.memory.peak_bytes == 580);
    --budget.free_vram_bytes;
    CHECK(sizer.solve(budget, 7).chunk_tokens == 64);
    budget.free_vram_bytes = 280;
    CHECK(sizer.solve(budget, 7).chunk_tokens == 32);
    --budget.free_vram_bytes;
    CHECK(sizer.solve(budget, 7).status == Status::insufficient_memory);
    CHECK(sizer.solve(budget, 7, 31).chunk_tokens == 31);
    CHECK(sizer.solve({}, 7, 0).status == Status::ok);
    CHECK(sizer.solve({}, 7, 0).memory.peak_bytes == 0);

    budget.free_vram_bytes = 10000;
    CHECK(sizer.solve(budget, 0).chunk_tokens == 128);
    CHECK(sizer.solve(budget, 0, 127).chunk_tokens == 96);
    budget.scratch_limit_bytes = 319;
    CHECK(sizer.solve(budget, 0).chunk_tokens == 32);
    budget.scratch_limit_bytes = 320;
    CHECK(sizer.solve(budget, 0).chunk_tokens == 64);

    model.kv_page_tokens = 64;
    model.kv_page_bytes = 500;
    const prefill::ChunkBudgetSizer paged(model, {32, 512, 32});
    budget.scratch_limit_bytes = prefill::unlimited;
    budget.kv_headroom_bytes = 500;
    CHECK(paged.solve(budget, 32).chunk_tokens == 96);
    CHECK(paged.solve(budget, 33).chunk_tokens == 64);
    budget.kv_headroom_bytes = 0;
    CHECK(paged.solve(budget, 32).chunk_tokens == 32);
    CHECK(paged.solve(budget, 64).status == Status::insufficient_memory);

    const prefill::ChunkBudgetSizer scores(
        {.attention = prefill::AttentionMode::materialized, .attention_bytes = 1}, {6, 22, 3});
    CHECK(scores.solve({441}, 0).chunk_tokens == 21);
    CHECK(scores.solve({441}, 12).chunk_tokens == 15);
    CHECK(scores.solve({441}, 13).chunk_tokens == 15);
    CHECK(scores.solve({441}, 14).chunk_tokens == 15);
    CHECK(scores.solve({441}, 15).chunk_tokens == 12);
    CHECK(scores.solve({441}, 0, 5).chunk_tokens == 5);
    CHECK(scores.solve({35}, 0, 6).status == Status::insufficient_memory);
}
