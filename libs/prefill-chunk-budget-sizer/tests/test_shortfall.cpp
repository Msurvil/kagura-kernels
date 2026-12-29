#include "check.hpp"

#include <prefill/chunk_budget_sizer.hpp>

int main() {
    using prefill::Status;
    constexpr std::uint64_t mib = 1024 * 1024;
    constexpr prefill::MemoryModel model{
        .fixed_bytes = 3 * mib,
        .hidden_bytes_per_token = mib / 8,
        .attention_bytes = mib / 16,
        .kv_page_tokens = 32,
        .kv_page_bytes = 2 * mib,
    };
    constexpr prefill::ChunkBudgetSizer sizer(model);
    prefill::Budget budget{10 * mib, mib / 2, 5 * mib, 2 * mib - 1};
    const auto failed = sizer.solve(budget, 0);
    CHECK(failed.status == Status::insufficient_memory && failed.chunk_tokens == 0);
    CHECK(failed.memory.peak_bytes == 11 * mib && failed.memory.scratch_bytes == 6 * mib);
    CHECK(failed.shortfall.required_tokens == 32);
    CHECK(failed.shortfall.vram_bytes == 3 * mib / 2);
    CHECK(prefill::to_mib(failed.shortfall.vram_bytes) == 1.5);
    CHECK(prefill::to_mib(failed.shortfall.scratch_bytes) == 1.0);
    CHECK(failed.shortfall.kv_bytes == 1);
    CHECK(prefill::to_mib(failed.shortfall.kv_bytes) == 1.0 / 1048576.0);

    budget.free_vram_bytes += failed.shortfall.vram_bytes;
    budget.scratch_limit_bytes += failed.shortfall.scratch_bytes;
    budget.kv_headroom_bytes += failed.shortfall.kv_bytes;
    const auto exact = sizer.solve(budget, 0);
    CHECK(exact.status == Status::ok && exact.chunk_tokens == 32);
    CHECK(exact.shortfall.required_tokens == 0 && exact.shortfall.vram_bytes == 0);
    --budget.free_vram_bytes;
    CHECK(sizer.solve(budget, 0).shortfall.vram_bytes == 1);

    const auto tail = sizer.solve({mib, 2 * mib}, 31, 1);
    CHECK(tail.status == Status::insufficient_memory && tail.chunk_tokens == 0);
    CHECK(tail.shortfall.required_tokens == 1);
    CHECK(tail.shortfall.vram_bytes == 4 * mib + 3 * mib / 16);
    CHECK(tail.shortfall.kv_bytes == 0 && tail.shortfall.scratch_bytes == 0);
    const prefill::ChunkBudgetSizer zero_cost({});
    CHECK(zero_cost.solve({0, 10}, 0).shortfall.vram_bytes == 10);
}
