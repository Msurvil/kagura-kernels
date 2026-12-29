#include "support.hpp"

namespace h2d = prefill_h2d;
using test::p;

int main() {
    test::Buffers<> buffers;
    const std::array<h2d::ExpertSlot, 4> slots{{
        {2, 4 * p - 3, 5, 8 * p}, {0, p + 17, 4 * p, 17},
        {1, p + 17, 1, 0}, {3, 7 * p + 99, 7, 10 * p}
    }};

    // Shared source pages, including an identical starting address. Scatter
    // only payload, even when a slot straddles several staging buffers.
    const auto result = buffers.run(slots, {0, 2 * p});
    CHECK(result && result.dma_count == 4 && result.remap_count == 6);
    CHECK(result.requested_bytes == 4 * p + 13);
    CHECK(result.dma_bytes == 6 * p && result.gap_bytes == 0);
    CHECK(buffers.ops[0] == h2d::DmaOp{p, 2 * p, 0});
    CHECK(buffers.ops[1] == h2d::DmaOp{3 * p, 2 * p, 2 * p});
    CHECK(buffers.ops[2] == h2d::DmaOp{5 * p, p, 4 * p});
    CHECK(buffers.ops[3] == h2d::DmaOp{7 * p, p, 5 * p});
    CHECK(buffers.maps[0] == h2d::ScatterRemap{1, 0, 17, 1, 0});
    CHECK(buffers.maps[1] == h2d::ScatterRemap{0, 0, 17, 2 * p - 17, 17});
    CHECK(buffers.maps[2] == h2d::ScatterRemap{0, 1, 0, 2 * p, 2 * p});
    CHECK(buffers.maps[3] == h2d::ScatterRemap{0, 2, 0, 17, 4 * p});
    CHECK(buffers.maps[4] == h2d::ScatterRemap{2, 1, p - 3, 5, 8 * p});
    CHECK(buffers.maps[5] == h2d::ScatterRemap{3, 3, 99, 7, 10 * p});

    const std::array<h2d::ExpertSlot, 2> edges{{
        {9, p - 1, 1, 0}, {7, 2 * p, 1, 1}
    }};
    const auto merged = buffers.run(edges, {p, 3 * p});
    CHECK(merged && merged.dma_count == 1 && merged.gap_bytes == p);
    CHECK(buffers.maps[0] == h2d::ScatterRemap{9, 0, p - 1, 1, 0});
    CHECK(buffers.maps[1] == h2d::ScatterRemap{7, 0, 2 * p, 1, 1});
}
