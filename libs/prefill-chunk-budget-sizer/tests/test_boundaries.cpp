#include "check.hpp"

#include <prefill/chunk_budget_sizer.hpp>

#include <array>

int main() {
    using prefill::Status;
    constexpr auto max_u64 = prefill::unlimited;
    constexpr prefill::ChunkLimits full{1, max_u64, 1};
    constexpr prefill::Budget all{max_u64};
    std::array<std::uint64_t, 2> chunks{};
    for (auto limits : std::array<prefill::ChunkLimits, 4>{
             {{0, 32, 1}, {1, 32, 0}, {32, 31, 32}, {33, 64, 32}}}) {
        const prefill::ChunkBudgetSizer invalid({}, limits);
        CHECK(invalid.solve(all, 0).status == Status::invalid_config);
        CHECK(invalid.plan(all, 0, 1, chunks).status == Status::invalid_config);
    }
    prefill::MemoryModel bad{.kv_page_tokens = 0};
    CHECK(prefill::estimate_peak(bad, 0, 0).status == Status::invalid_config);
    bad.kv_page_tokens = 1;
    bad.attention = static_cast<prefill::AttentionMode>(42);
    CHECK(prefill::ChunkBudgetSizer(bad).solve(all, 0).status == Status::invalid_config);

    const prefill::ChunkBudgetSizer linear({.hidden_bytes_per_token = 1}, full);
    CHECK(linear.solve(all, 0).chunk_tokens == max_u64);
    CHECK(linear.solve(all, max_u64 - 7).chunk_tokens == 7);
    CHECK(linear.solve(all, max_u64).status == Status::arithmetic_overflow);
    CHECK(linear.plan(all, 1, max_u64, chunks).status == Status::arithmetic_overflow);
    CHECK(linear.plan(all, 0, max_u64, chunks).planned_tokens == max_u64);
    CHECK(chunks[0] == max_u64);
    const prefill::ChunkBudgetSizer square(
        {.attention = prefill::AttentionMode::materialized, .attention_bytes = 1}, full);
    CHECK(square.solve(all, 0).chunk_tokens == 4294967295ULL);
    const prefill::ChunkBudgetSizer giant_tile({}, {max_u64, max_u64, max_u64});
    CHECK(giant_tile.solve({}, 0).chunk_tokens == max_u64);

    prefill::MemoryModel model{.hidden_bytes_per_token = max_u64, .qkv_bytes_per_token = 1};
    CHECK(prefill::estimate_peak(model, 0, 1).status == Status::arithmetic_overflow);
    model.qkv_bytes_per_token = 0;
    CHECK(prefill::estimate_peak(model, 0, 2).status == Status::arithmetic_overflow);
    model.attention_bytes = 1;
    CHECK(prefill::estimate_peak(model, 0, 1).status == Status::arithmetic_overflow);
    model = {.fixed_bytes = max_u64, .kv_page_bytes = 1};
    CHECK(prefill::estimate_peak(model, 0, 1).status == Status::arithmetic_overflow);
    model = {.kv_page_tokens = max_u64, .kv_page_bytes = max_u64};
    CHECK(prefill::estimate_peak(model, 1, max_u64 - 1).memory.kv_growth_bytes == 0);
    CHECK(prefill::estimate_peak(model, 0, max_u64).memory.kv_growth_bytes == max_u64);
    model.kv_page_tokens = 1;
    CHECK(prefill::estimate_peak(model, 0, 2).status == Status::arithmetic_overflow);

    const prefill::ChunkBudgetSizer huge({.fixed_bytes = max_u64}, full);
    const auto gap = huge.solve({max_u64, 1}, 0);
    CHECK(gap.status == Status::insufficient_memory && gap.shortfall.vram_bytes == 1);
    CHECK(huge.solve({0, 1}, 0).status == Status::arithmetic_overflow);
    CHECK(huge.solve({0, 1}, 0, 0).status == Status::ok);

    // At offset 6 the next 4 x 10 score block overflows. All three blocks
    // for the 4 + 4 + 2 split are representable and fit.
    const prefill::ChunkBudgetSizer wide(
        {.attention = prefill::AttentionMode::materialized, .attention_bytes = max_u64 / 36},
        {4, 6, 2});
    std::array<std::uint64_t, 3> adjusted{};
    CHECK(wide.solve(all, 6, 4).status == Status::arithmetic_overflow);
    CHECK(wide.plan(all, 0, 10, adjusted).status == Status::ok);
    CHECK(adjusted[0] == 4 && adjusted[1] == 4 && adjusted[2] == 2);
}
