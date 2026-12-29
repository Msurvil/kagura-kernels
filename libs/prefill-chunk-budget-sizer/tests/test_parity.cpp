#include "reference.hpp"

#include <array>

namespace test {

// Explore all legal splits, including paths that start below the largest fit.
bool reachable(const prefill::MemoryModel& m, const prefill::ChunkLimits& limits,
               const prefill::Budget& b, std::uint64_t context, std::uint64_t prompt) {
    std::array<bool, 65> seen{};
    seen[0] = true;
    for (std::uint64_t offset = 0; offset < prompt; ++offset) {
        if (!seen[offset]) {
            continue;
        }
        for (std::uint64_t c = 1; c <= limits.max_chunk && offset + c <= prompt; ++c) {
            const bool legal = c < limits.min_chunk ? offset + c == prompt : c % limits.tile_align == 0;
            if (legal && reference::fits(m, b, context, offset, c)) {
                seen[offset + c] = true;
            }
        }
    }
    return seen[prompt];
}

} // namespace test

int main() {
    std::array<std::uint64_t, 64> chunks{};
    for (std::uint64_t tile = 1; tile <= 4; ++tile) {
        for (std::uint64_t width = 1; width <= 4; ++width) {
            const prefill::ChunkLimits limits{width * tile, (width + 2) * tile + 1, tile};
            for (std::uint64_t i = 0; i < 64; ++i) {
                const auto mode = i % 2 ? prefill::AttentionMode::materialized
                                        : prefill::AttentionMode::flash_tiled;
                const prefill::MemoryModel m{
                    .fixed_bytes = 3, .qkv_bytes_per_token = i % 5, .attention = mode,
                    .attention_bytes = 1, .kv_page_tokens = i % 7 + 1, .kv_page_bytes = i % 11};
                const prefill::ChunkBudgetSizer sizer(m, limits);
                const prefill::Budget b{10 + 19 * i, i % 6, 9 + 13 * i, 7 + i * 4};
                const auto context = i % 13;
                for (std::uint64_t prompt = 0; prompt <= 64; ++prompt) {
                    ++test::trial;
                    reference::verify_solve(m, limits, b, context, prompt, sizer.solve(b, context, prompt));
                    const auto result = sizer.plan(b, context, prompt, chunks);
                    reference::verify_plan(m, limits, b, context, prompt, result, chunks);
                    CHECK((result.status == prefill::Status::ok) ==
                          test::reachable(m, limits, b, context, prompt));
                }
            }
        }
    }
}
