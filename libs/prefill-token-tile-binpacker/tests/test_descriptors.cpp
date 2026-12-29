#include "test_support.hpp"

int main() {
    using enum prefill::ExpertKind;
    constexpr std::array counts{0u, 1u, 4u, 5u, 16u, 17u, 33u, 64u, 65u, 97u, 113u};
    const auto out = test::pack(counts, {1, 4});
    const std::vector<prefill::ExpertKind> kinds{
        Inactive, SmallGemv, SmallGemv, TiledGemm, TiledGemm, TiledGemm,
        SplitTile, TiledGemm, SplitTile, SplitTile, SplitTile};
    const std::vector<prefill::Block> expected{
        {7, 0, 64, 64}, {8, 0, 64, 64}, {9, 0, 64, 64}, {10, 0, 64, 64}, {10, 64, 49, 64},
        {5, 0, 17, 32}, {6, 0, 32, 32}, {9, 64, 32, 32},
        {3, 0, 5, 16}, {4, 0, 16, 16}, {6, 32, 1, 16}, {8, 64, 1, 16}, {9, 96, 1, 16},
        {2, 0, 4, 4}, {1, 0, 1, 1}};
    CHECK(out.kinds == kinds);
    CHECK(out.blocks == expected);
    CHECK(out.result.launch_count() == 4);

    for (const auto policy : test::policies) {
        if (policy == prefill::Policy::Adaptive) {
            continue;
        }
        const auto fixed = test::pack(counts, {3, 0, policy});
        const auto width = policy == prefill::Policy::Fixed64 ? 64u
                         : policy == prefill::Policy::Fixed32 ? 32u : 16u;
        CHECK(fixed.result.launch_count() == 1);
        std::size_t index = 0;
        for (std::uint32_t id = 1; id < counts.size(); ++id) {
            CHECK(fixed.kinds[id] == (counts[id] > width ? SplitTile : TiledGemm));
            for (std::uint32_t pos = 0; pos < counts[id]; pos += width) {
                const auto left = counts[id] - pos;
                CHECK(fixed.blocks.at(index++) == prefill::Block{id, pos, left < width ? left : width, width});
            }
        }
        CHECK(index == fixed.blocks.size());
    }
}
