#include "check.hpp"

#include <prefill/chunk_budget_sizer.hpp>

#include <array>
#include <new>

namespace test {
extern std::size_t allocations;
} // namespace test

int main() {
    const auto before = test::allocations;
    ::operator delete(::operator new(1));
    ::operator delete[](::operator new[](64, std::align_val_t{64}), std::align_val_t{64});
    CHECK(test::allocations == before + 2);
    const auto baseline = test::allocations;
    constexpr prefill::MemoryModel model{
        .hidden_bytes_per_token = 4, .attention = prefill::AttentionMode::materialized,
        .attention_bytes = 1, .kv_page_tokens = 16, .kv_page_bytes = 64};
    const prefill::ChunkBudgetSizer sizer(model, {32, 256, 32});
    std::array<std::uint64_t, 128> chunks{};
    for (std::uint64_t i = 0; i < 1000; ++i) {
        CHECK(prefill::estimate_peak(model, i, 32).status == prefill::Status::ok);
        CHECK(sizer.solve({500000}, i).chunk_tokens == 256);
        CHECK(sizer.solve({}, i).status == prefill::Status::insufficient_memory);
        CHECK(sizer.plan({500000}, i, 4095, chunks).planned_tokens == 4095);
    }
    CHECK(test::allocations == baseline);
}
