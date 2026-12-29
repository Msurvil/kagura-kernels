#include "test_support.hpp"

int main() {
    constexpr std::array counts{64u, 64u, 64u, 64u, 64u};
    const auto fixed = test::pack(counts, {4, 0, prefill::Policy::Fixed64});
    CHECK(fixed.result.makespan == 128);
    CHECK(fixed.result.placement(4) == prefill::Placement{1, 0});

    const auto out = test::pack(counts, {4, 0});
    CHECK(out.result.makespan == 80);
    CHECK(out.result.wave_count == 2);
    CHECK(out.result.batches[0] == prefill::Batch{64, 0, 4, 0, 1});
    CHECK(out.result.batches[1] == prefill::Batch{32, 4, 0, 1, 0});
    CHECK(out.result.batches[2] == prefill::Batch{16, 4, 4, 1, 1});
    CHECK(out.result.thread_group_utilization() == 1.0);
    for (std::uint32_t i = 0; i < 4; ++i) {
        CHECK(out.result.placement(i) == prefill::Placement{0, i});
        CHECK(out.result.placement(4 + i) == prefill::Placement{1, i});
        CHECK(out.blocks.at(4 + i) == prefill::Block{4, 16 * i, 16, 16});
    }
    CHECK(!out.result.placement(8));

    // The partial 64 wave already meets the lower bound, so retain it.
    const auto keep = test::pack(std::array{64u, 64u, 64u, 64u}, {5, 0});
    CHECK(keep.result.batches[0].block_count == 4);
    CHECK(keep.result.wave_count == 1);
    CHECK(keep.result.makespan == 64);

    // A partial 32 wave is affordable only after splitting the 64s.
    const auto halves = test::pack(std::array{64u, 64u, 64u, 32u}, {4, 0});
    CHECK(halves.result.batches[1] == prefill::Batch{32, 0, 7, 0, 2});
    CHECK(halves.result.makespan == 64);
    CHECK(halves.result.launch_count() == 1);

    const auto gemv = test::pack(std::array{1u, 3u, 2u, 4u, 3u}, {2, 4});
    CHECK(gemv.result.makespan == 4 + 3 + 1);
    CHECK(gemv.result.wave_count == 3);
    CHECK(gemv.result.launch_count() == 1);
    constexpr std::array order{3u, 1u, 4u, 2u, 0u};
    for (std::size_t i = 0; i < order.size(); ++i) {
        CHECK(gemv.blocks.at(i).expert_id == order[i]);
    }
}
