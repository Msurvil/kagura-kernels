#include "test_support.hpp"

#include <algorithm>
#include <functional>
#include <random>

namespace {

void compare(std::span<const std::uint32_t> counts, prefill::Options options) {
    using enum prefill::Policy;
    const auto first = test::pack(counts, options);
    const auto& stats = first.result;
    auto again = first;
    std::fill(again.blocks.begin(), again.blocks.end(), prefill::Block{});
    std::fill(again.kinds.begin(), again.kinds.end(), prefill::ExpertKind::Inactive);
    again.result = prefill::TileBinPacker(options).pack(counts, again.blocks, again.kinds);
    CHECK(again.blocks == first.blocks && again.kinds == first.kinds && again.result == stats);

    const auto tile = options.policy == Fixed64 ? 64u : options.policy == Fixed32 ? 32u : 16u;
    std::uint64_t useful = 0;
    std::uint64_t padded = 0;
    std::uint64_t gemm_rows = 0;
    std::vector<std::uint32_t> gemv;
    for (const auto c : counts) {
        useful += c;
        if (c > options.gemv_cutoff) {
            const auto rounded = c + (tile - c % tile) % tile;
            padded += rounded;
            gemm_rows += rounded;
        } else if (c != 0) {
            padded += c;
            gemv.push_back(c);
        }
    }
    std::sort(gemv.begin(), gemv.end(), std::greater<>{});
    const std::uint64_t wave_capacity = tile * options.lanes;
    auto duration = tile * ((gemm_rows + wave_capacity - 1) / wave_capacity);
    for (std::size_t i = 0; i < gemv.size(); i += options.lanes) {
        duration += gemv[i];
    }
    CHECK(stats.useful_tokens == useful && stats.padded_tokens == padded);
    CHECK(stats.makespan == duration);
    if (padded != 0) {
        CHECK(stats.padding_waste() == static_cast<double>(padded - useful) / static_cast<double>(padded));
    }

    std::size_t index = 0;
    std::uint64_t waves = 0;
    std::uint64_t elapsed = 0;
    std::uint64_t rows = 0;
    std::uint32_t launches = 0;
    for (const auto& batch : stats.batches) {
        CHECK(batch.first_block == index && batch.first_wave == waves);
        if (batch.block_count > 0) {
            ++launches;
            CHECK(batch.tile_m == 0 || options.policy == Adaptive || batch.tile_m == tile);
        }
        const auto end = index + batch.block_count;
        while (index < end) {
            std::uint32_t longest = 0;
            for (std::uint32_t lane = 0; lane < options.lanes && index < end; ++lane, ++index) {
                CHECK(stats.placement(index) == prefill::Placement{waves, lane});
                const auto& block = first.blocks.at(index);
                CHECK(batch.tile_m == 0 ? block.valid_tokens <= options.gemv_cutoff
                                         : block.padded_tokens == batch.tile_m);
                longest = (std::max)(longest, block.padded_tokens);
                rows += block.padded_tokens;
            }
            ++waves;
            elapsed += longest;
        }
        CHECK(batch.wave_count == waves - batch.first_wave);
    }
    CHECK(index == first.blocks.size() && !stats.placement(index));
    CHECK(waves == stats.wave_count && elapsed == duration && rows == padded);
    CHECK(stats.launch_count() == launches);
    if (waves != 0) {
        CHECK(stats.thread_group_utilization() == static_cast<double>(index)
            / static_cast<double>(waves * options.lanes));
    }
}

}  // namespace

int main() {
    // Moving the cutoff past the histogram boundary leaves these routes unchanged.
    constexpr std::array mixed{16u, 1u, 96u, 2u, 16u, 5u, 3u, 2u, 15u, 4u, 1u, 257u};
    const auto low = test::pack(mixed, {3, 16});
    const auto high = test::pack(mixed, {3, 17});
    CHECK(low.blocks == high.blocks && low.kinds == high.kinds && low.result == high.result);

    std::mt19937 rng(9217);
    for (unsigned trial = 0; trial < 256; ++trial) {
        std::vector<std::uint32_t> counts(rng() % 97);
        const auto lanes = static_cast<std::uint32_t>(rng() % 71 + 1);
        const auto cutoff = static_cast<std::uint32_t>(rng() % 90);
        for (auto& count : counts) {
            count = static_cast<std::uint32_t>(rng() % (trial % 2 == 0 ? 97 : 1025));
        }
        for (const auto policy : test::policies) {
            ::compare(counts, {lanes, cutoff, policy});
        }
    }
}
