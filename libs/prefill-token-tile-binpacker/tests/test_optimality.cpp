#include "test_support.hpp"

#include <algorithm>

namespace {

using Counts = std::array<std::uint32_t, 3>;
using Cost = std::array<std::uint64_t, 4>;

// Exhaust all ways to cover each expert's minimum padded extent separately.
// Every combination is realizable by emitting its tiles widest first.
void search(const Counts& counts, std::size_t id, Counts tiles, std::uint32_t lanes, Cost& best) {
    if (id == counts.size()) {
        Cost cost{};
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            const auto waves = (tiles[i] + lanes - 1) / lanes;
            cost[0] += waves * (16u << i);
            cost[1] += waves;
            cost[2] += tiles[i] != 0;
            cost[3] += tiles[i];
        }
        best = (std::min)(best, cost);
        return;
    }
    const auto units = (counts[id] + 15) / 16;
    for (std::uint32_t a = 0; 4 * a <= units; ++a) {
        for (std::uint32_t b = 0; 4 * a + 2 * b <= units; ++b) {
            const auto c = units - 4 * a - 2 * b;
            ::search(counts, id + 1, {tiles[0] + c, tiles[1] + b, tiles[2] + a}, lanes, best);
        }
    }
}

}  // namespace

int main() {
    constexpr std::array sizes{0u, 1u, 17u, 47u, 64u, 65u, 96u, 100u, 127u, 131u};
    for (const auto a : sizes) {
        for (const auto b : sizes) {
            for (const auto c : sizes) {
                const Counts counts{a, b, c};
                for (std::uint32_t lanes = 1; lanes <= 8; ++lanes) {
                    Cost best{1000000, 0, 0, 0};
                    ::search(counts, 0, {}, lanes, best);
                    const auto plan = test::pack(counts, {lanes, 0}).result;
                    CHECK(plan.padded_tokens == 16 * ((a + 15) / 16 + (b + 15) / 16 + (c + 15) / 16));
                    CHECK(best == Cost{plan.makespan, plan.wave_count, plan.launch_count(), plan.block_count});
                }
            }
        }
    }
}
