#include "support.hpp"

#include <limits>

namespace h2d = prefill_h2d;
using h2d::Status;
using test::p;

int main() {
    test::Buffers<> buffers;
    constexpr auto top = (std::numeric_limits<test::U64>::max)();
    constexpr auto last = top - (p - 1);
    const auto empty = buffers.run({}, {}, {top, 0});
    CHECK(empty && empty.dma_count == 0 && empty.remap_count == 0 && empty.dma_bytes == 0);
    CHECK(buffers.run({}, {}, {top, 1}).status == Status::address_overflow);
    CHECK(buffers.run({}, {0, p - 1}).status == Status::invalid_chunk_size);

    constexpr h2d::HostArena partial{p + 1, 4 * p - 2};
    const auto check = [&](h2d::ExpertSlot slot, Status expected) {
        CHECK(buffers.run(std::span{&slot, 1}, {}, partial).status == expected);
    };
    check({1, p + 1, 1, 0}, Status::outside_arena);
    check({2, 4 * p, 1, 0}, Status::outside_arena);
    check({3, 2 * p, 2 * p, top - 2 * p}, Status::ok);
    CHECK(buffers.ops[0] == h2d::DmaOp{2 * p, 2 * p, 0});
    check({4, 2 * p, 0, 0}, Status::empty_slot);
    check({5, 0, 2 * p, 0}, Status::outside_arena);
    check({6, 3 * p, 2 * p, 0}, Status::outside_arena);
    check({7, 2 * p, 2, top - 1}, Status::address_overflow);
    check({8, top - 1, 2, 0}, Status::address_overflow);

    const std::array<h2d::ExpertSlot, 2> overlap{{
        {0, 0, p, p - 1}, {1, p, p, 0}
    }};
    CHECK(buffers.run(overlap).status == Status::overlapping_destinations);

    const std::array<h2d::ExpertSlot, 2> high{{
        {1, last - 1, 1, top - 1}, {2, last - 2 * p, 1, 0}
    }};
    const auto result = buffers.run(high, {top, top}, {0, top});
    CHECK(result && result.dma_count == 1);
    CHECK(buffers.ops[0] == h2d::DmaOp{last - 2 * p, 2 * p, 0});
    CHECK(buffers.maps[1] == h2d::ScatterRemap{1, 0, 2 * p - 1, 1, top - 1});

    const std::array<h2d::ExpertSlot, 1> beyond{{{0, last, 1, 0}}};
    CHECK(buffers.run(beyond, {}, {0, top}).status == Status::outside_arena);

    // Default gap limit, with the final required page exactly on the chunk cap.
    const h2d::PlanOptions options{64 * 1024, 4 * 1024 * 1024, h2d::DmaCostModel{}};
    std::array<h2d::ExpertSlot, 2> full{{
        {0, 0, 1007 * p, p}, {1, 1023 * p, p, 0}
    }};
    const auto exact = buffers.run(full, options);
    CHECK(exact && exact.dma_count == 1 && exact.dma_bytes == 4 * 1024 * 1024);
    CHECK(exact.effective_gap_bytes == 65536 && exact.gap_bytes == 65536);
    full[0].byte_len -= p;
    const auto over = buffers.run(full, options);
    CHECK(over && over.dma_count == 2 && over.gap_bytes == 0);
}
