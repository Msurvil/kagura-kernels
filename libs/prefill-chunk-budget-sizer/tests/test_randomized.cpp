#include "reference.hpp"

#include <array>
#include <random>

int main() {
    constexpr std::uint64_t trials = 25000;
    constexpr std::uint64_t mib = 1024 * 1024;
    std::mt19937_64 random(0xA76B02E15DULL);
    std::array<std::uint64_t, 1024> chunks{};
    std::uint64_t completed = 0;
    std::uint64_t emitted = 0;
    std::uint64_t partial = 0;
    for (test::trial = 0; test::trial < trials; ++test::trial) {
        const auto tile = std::uint64_t{8} << (random() % 4);
        const prefill::ChunkLimits limits{tile, tile + random() % 2048, tile};
        const auto context = random() % 131073;
        const auto prompt = 1 + random() % 8192;
        const auto page = 1 + random() % 128;
        const bool flash = (random() & 1) != 0;
        const prefill::MemoryModel m{
            .fixed_bytes = random() % (512 * mib),
            .hidden_bytes_per_token = random() % 65536,
            .qkv_bytes_per_token = random() % 98304,
            .mlp_act_bytes_per_token = random() % 262144,
            .moe_dispatch_bytes_per_token = random() % 131072,
            .logits_tail_bytes_per_token = random() % 262144,
            .attention = flash ? prefill::AttentionMode::flash_tiled : prefill::AttentionMode::materialized,
            .attention_bytes = flash ? random() % 65536 : random() % 256,
            .kv_page_tokens = page,
            .kv_page_bytes = page * (random() % 524288),
        };
        const auto margin = random() % (256 * mib);
        const auto total_kv = reference::kv(m, context, prompt);
        const auto final_scratch = reference::cost(m, context + prompt, tile).scratch_bytes;
        prefill::Budget budget{};
        switch (test::trial % 4) {
        case 0:
        case 1:
            // Room for at least a tile at the very end of the prompt.
            budget = {margin + m.fixed_bytes + final_scratch + total_kv + random() % (2048 * mib),
                      margin, final_scratch + random() % (1024 * mib), total_kv + random() % mib};
            break;
        case 2:
            budget = {random() % (24576 * mib), margin, random() % (4096 * mib), random() % (4096 * mib)};
            break;
        default: {
            // Exercise exact and one-byte-below thresholds at a random tile.
            const auto c = tile * (1 + random() % (limits.max_chunk / tile));
            const auto at_tile = reference::cost(m, context, c);
            budget = {at_tile.peak_bytes + margin - (random() & 1), margin,
                      at_tile.scratch_bytes, at_tile.kv_growth_bytes};
            break;
        }
        }
        const prefill::ChunkBudgetSizer sizer(m, limits);
        reference::verify_solve(m, limits, budget, context, prompt, sizer.solve(budget, context, prompt));
        const auto plan = sizer.plan(budget, context, prompt, chunks);
        reference::verify_plan(m, limits, budget, context, prompt, plan, chunks);
        if (test::trial % 4 < 2) {
            CHECK(plan.status == prefill::Status::ok);
        }
        completed += plan.status == prefill::Status::ok;
        partial += plan.status != prefill::Status::ok && plan.planned_tokens != 0;
        emitted += plan.chunk_count;
    }
    CHECK(completed >= 12500 && completed < trials && partial > 1000);
    std::printf("%llu trials, %llu complete, %llu partial, %llu chunks verified\n",
                static_cast<unsigned long long>(trials), static_cast<unsigned long long>(completed),
                static_cast<unsigned long long>(partial), static_cast<unsigned long long>(emitted));
}
