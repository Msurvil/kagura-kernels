#include "test_support.hpp"

#include <limits>

int main() {
    using enum prefill::Status;
    using prefill::ExpertKind;
    const auto empty = test::pack({}, {8}).result;
    CHECK(empty.block_count == 0 && empty.wave_count == 0 && empty.makespan == 0);
    CHECK(empty.launch_count() == 0 && empty.padding_waste() == 0.0);
    CHECK(empty.thread_group_utilization() == 0.0 && !empty.placement(0));
    const auto idle = test::pack(std::array{0u, 0u, 0u}, {8});
    CHECK(idle.result == empty);
    CHECK(idle.kinds == std::vector<ExpertKind>(3, ExpertKind::Inactive));

    constexpr std::array counts{0u, 65u, 4u};
    constexpr prefill::Block guard{9, 9, 9, 9};
    std::array blocks{guard, guard, guard, guard};
    std::array kinds{ExpertKind::SplitTile, ExpertKind::SplitTile, ExpertKind::SplitTile,
                     ExpertKind::SplitTile};
    const auto initial_blocks = blocks;
    const auto initial_kinds = kinds;
    const prefill::TileBinPacker packer({1, 4});
    const auto short_blocks = packer.pack(counts, std::span(blocks).first(2), kinds);
    CHECK(short_blocks.status == InsufficientStorage && short_blocks.block_count == 3);
    CHECK(!short_blocks.placement(0));
    CHECK(blocks == initial_blocks && kinds == initial_kinds);
    CHECK(packer.pack(counts, blocks, std::span(kinds).first(2)).status == InsufficientStorage);
    CHECK(blocks == initial_blocks && kinds == initial_kinds);
    CHECK(prefill::TileBinPacker({0}).pack(counts, blocks, kinds).status == InvalidLaneCount);
    constexpr auto invalid = static_cast<prefill::Policy>(255);
    CHECK(prefill::TileBinPacker({1, 0, invalid}).pack(counts, blocks, kinds).status == InvalidPolicy);
    CHECK(blocks == initial_blocks && kinds == initial_kinds);
    CHECK(packer.pack(counts, blocks, kinds).status == Ok);
    CHECK(blocks.back() == guard && kinds.back() == ExpertKind::SplitTile);

    constexpr auto limit = (std::numeric_limits<std::uint32_t>::max)();
    constexpr std::array huge{limit, limit, limit};
    const auto probe = packer.pack(huge, {}, {});
    CHECK(probe.status == InsufficientStorage);
    CHECK(probe.block_count == 3ull * (1ull << 26));
    const auto wide = test::pack(huge, {limit, limit}).result;
    CHECK(wide.useful_tokens == 3ull * limit && wide.padded_tokens == 3ull * limit);
    CHECK(wide.makespan == limit && wide.wave_count == 1);
    CHECK(wide.thread_group_utilization() == 3.0 / limit);
    CHECK(!wide.placement((std::numeric_limits<std::uint64_t>::max)()));
    CHECK(test::pack(huge, {1, limit}).result.makespan == 3ull * limit);
    const auto sparse = test::pack(std::array{129u}, {limit, 0}).result;
    CHECK(sparse.block_count == 9 && sparse.makespan == 16);
}
