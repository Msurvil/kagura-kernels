#include "support.hpp"

namespace h2d = prefill_h2d;
using test::p;

int main() {
    test::Buffers<> buffers;
    const std::array<h2d::ExpertSlot, 4> slots{{
        {4, 12 * p, p, 0}, {2, 3 * p, 2 * p, p}, {3, 7 * p, 2 * p, 3 * p},
        {1, p, 2 * p, 5 * p}
    }};

    const auto contiguous = buffers.run(slots, {0, 16 * p});
    CHECK(contiguous && contiguous.dma_count == 3 && contiguous.remap_count == 4);
    CHECK(contiguous.dma_bytes == 7 * p && contiguous.gap_bytes == 0);
    CHECK(buffers.ops[0] == h2d::DmaOp{p, 4 * p, 0});
    CHECK(buffers.ops[1] == h2d::DmaOp{7 * p, 2 * p, 4 * p});
    CHECK(buffers.ops[2] == h2d::DmaOp{12 * p, p, 6 * p});

    const auto limited = buffers.run(slots, {3 * p - 1, 16 * p});
    CHECK(limited && limited.dma_count == 2 && limited.effective_gap_bytes == 2 * p);
    CHECK(limited.gap_bytes == 2 * p && limited.dma_bytes == 9 * p);
    CHECK(buffers.ops[0] == h2d::DmaOp{p, 8 * p, 0});
    CHECK(buffers.ops[1] == h2d::DmaOp{12 * p, p, 8 * p});

    const auto all = buffers.run(slots, {3 * p, 12 * p});
    CHECK(all && all.dma_count == 1 && all.gap_bytes == 5 * p);
    CHECK(buffers.ops[0] == h2d::DmaOp{p, 12 * p, 0});

    // Both possible pairs fit. The first pair wastes more bytes.
    const std::array<h2d::ExpertSlot, 3> choices{{
        {0, 0, p, 0}, {1, 3 * p, p, p}, {2, 5 * p, p, 2 * p}
    }};
    const auto best = buffers.run(choices, {2 * p, 4 * p});
    CHECK(best && best.dma_count == 2 && best.gap_bytes == p);
    CHECK(buffers.ops[0] == h2d::DmaOp{0, p, 0});
    CHECK(buffers.ops[1] == h2d::DmaOp{3 * p, 3 * p, p});

    // The middle run must be split to achieve two submissions.
    const std::array<h2d::ExpertSlot, 3> split{{
        {0, 0, p, 0}, {1, 2 * p, 4 * p, p}, {2, 7 * p, p, 5 * p}
    }};
    const auto result = buffers.run(split, {p, 5 * p - 1});
    CHECK(result && result.dma_count == 2 && result.remap_count == 4);
    CHECK(buffers.ops[0] == h2d::DmaOp{0, 4 * p, 0});
    CHECK(buffers.ops[1] == h2d::DmaOp{4 * p, 4 * p, 4 * p});
}
