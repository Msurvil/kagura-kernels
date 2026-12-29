#include "support.hpp"

#include <algorithm>

namespace h2d = prefill_h2d;
using test::p;

int main() {
    // There are two equally cheap ways to pair the first three page runs.
    // Equal host starts and repeated opaque tags must also be deterministic.
    std::array<h2d::ExpertSlot, 6> slots{{
        {7, 0, p, p}, {7, 2 * p, p, 0}, {7, 4 * p, p, 2 * p},
        {3, 4 * p, p, 3 * p}, {4, 17 * p + 1, 6 * p, 4 * p}, {5, 4 * p + 1, 11, 10 * p}
    }};
    const auto by_destination = [](const auto& a, const auto& b) {
        return a.dst_vram_offset < b.dst_vram_offset;
    };
    std::sort(slots.begin(), slots.end(), by_destination);
    test::Buffers<> expected;
    test::Buffers<> actual;
    const h2d::PlanOptions options{3 * p, 3 * p, h2d::DmaCostModel{6, 12}};
    const auto baseline = expected.run(slots, options);
    CHECK(baseline && baseline.dma_count == 5 && baseline.remap_count == 8);
    CHECK(expected.ops[0] == h2d::DmaOp{0, p, 0});
    CHECK(expected.ops[1] == h2d::DmaOp{2 * p, 3 * p, p});

    int permutations = 0;
    do {
        const auto result = actual.run(slots, options);
        CHECK(result == baseline);
        CHECK(actual.ops == expected.ops);
        CHECK(actual.maps == expected.maps);
        ++permutations;
    } while (std::next_permutation(slots.begin(), slots.end(), by_destination));
    CHECK(permutations == 720);
}
