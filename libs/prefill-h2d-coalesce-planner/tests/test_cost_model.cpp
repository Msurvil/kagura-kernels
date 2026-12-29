#include "support.hpp"

#include <cmath>
#include <limits>

namespace h2d = prefill_h2d;
using test::p;

int main() {
    constexpr h2d::DmaCostModel typical{10, 24};
    CHECK(typical.valid());
    CHECK(typical.submit_bytes() == 240000);
    CHECK(typical.optimal_gap_bytes(1000000) == 240000);
    CHECK(typical.optimal_gap_bytes(65536) == 65536);
    CHECK(typical.transfer_time_us(3, 480000) == 50);
    CHECK(typical.transfer_time_us(1, 240000) == typical.transfer_time_us(2, 0));

    test::Buffers<> buffers;
    const auto inf = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto model : {h2d::DmaCostModel{-1, 1}, {1, 0}, {1, -1}, {nan, 1},
                             {inf, 1}, {1, inf}, {1, nan}, {1e300, 1e300}}) {
        CHECK(!model.valid());
        CHECK(model.optimal_gap_bytes(4096) == 0);
        CHECK(buffers.run({}, {p, p, model}).status == h2d::Status::invalid_cost_model);
    }
    constexpr auto top = (std::numeric_limits<test::U64>::max)();
    const h2d::DmaCostModel enormous{0x1p64, 0.001};
    CHECK(enormous.valid() && enormous.optimal_gap_bytes(top) == top);

    // Two one-page gaps together save just one submission under this cap.
    const std::array<h2d::ExpertSlot, 3> slots{{
        {0, 0, p, 0}, {1, 2 * p, 4 * p, p}, {2, 7 * p, p, 5 * p}
    }};
    const auto solve = [&](double submit) {
        return buffers.run(slots, {8 * p, 4 * p, h2d::DmaCostModel{submit, 4.096}});
    };
    CHECK(solve(0).effective_gap_bytes == 0);
    const auto below = solve(std::nextafter(2.0, 0.0));
    CHECK(below && below.effective_gap_bytes == p);
    CHECK(below.dma_count == 3 && below.gap_bytes == 0);
    const auto tie = solve(2);
    CHECK(tie && tie.dma_count == 2 && tie.gap_bytes == 2 * p);
    CHECK(solve(std::nextafter(2.0, 3.0)).dma_count == 2);

    // Preserve a one-ULP decision even with a huge common payload.
    constexpr auto length = top - (p - 1);
    const std::array<h2d::ExpertSlot, 2> large{{
        {0, 0, p, 0}, {1, 2 * p, length - 2 * p, p}
    }};
    const auto large_plan = [&](double submit) {
        return buffers.run(large, {p, top, h2d::DmaCostModel{submit, 4.096}}, {0, top});
    };
    CHECK(large_plan(std::nextafter(1.0, 0.0)).dma_count == 2);
    CHECK(large_plan(1.0).dma_count == 1);
    CHECK(large_plan(1.0).dma_bytes == length);
}
