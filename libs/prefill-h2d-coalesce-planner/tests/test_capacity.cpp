#include "support.hpp"

#include <limits>

namespace h2d = prefill_h2d;
using h2d::Status;
using test::p;

int main() {
    test::Buffers<2, 5> buffers;
    buffers.ops.fill({42, 42, 42});
    buffers.maps.fill({7, 7, 7, 7, 7});
    const auto saved_ops = buffers.ops;
    const auto saved_maps = buffers.maps;
    const std::array<h2d::ExpertSlot, 2> slots{{
        {0, 0, 3 * p, 0}, {1, 2 * p - 5, 5, 3 * p}
    }};
    const auto attempt = [&](std::size_t scratch, std::size_t ops, std::size_t maps) {
        return h2d::plan(test::arena, slots, {0, p}, std::span{buffers.work}.first(scratch),
                         std::span{buffers.ops}.first(ops), std::span{buffers.maps}.first(maps));
    };
    CHECK(attempt(1, 5, 5).status == Status::insufficient_workspace);
    auto sizes = attempt(2, 0, 0);
    CHECK(sizes.status == Status::insufficient_output);
    CHECK(sizes.dma_count == 3 && sizes.remap_count == 4 && sizes.dma_bytes == 3 * p);
    CHECK(attempt(2, 2, 5) == sizes);
    CHECK(attempt(2, 5, 3) == sizes);
    CHECK(buffers.ops == saved_ops && buffers.maps == saved_maps);

    sizes.status = Status::ok;
    CHECK(attempt(2, 3, 4) == sizes);
    CHECK(buffers.ops[3] == saved_ops[3] && buffers.maps[4] == saved_maps[4]);

    // Counting must take work proportional to slots, even with quadrillions of DMAs.
    constexpr auto top = (std::numeric_limits<test::U64>::max)();
    constexpr auto length = top - (p - 1);
    const std::array<h2d::ExpertSlot, 1> huge{{{0, 0, length, 0}}};
    const auto total = buffers.run(huge, {0, p}, {0, top});
    CHECK(total.status == Status::insufficient_output);
    CHECK(total.dma_count == length / p && total.remap_count == length / p);
    CHECK(total.dma_bytes == length && total.requested_bytes == length);
}
