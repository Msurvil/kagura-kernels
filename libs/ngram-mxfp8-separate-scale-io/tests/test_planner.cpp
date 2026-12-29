#include "ngram/planner.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

using namespace ngram;

int main() {
    CoalescedReadPlanner planner({100, 4096}, 7);
    const RowId ids[]{97, 2, 0, 2, 1, 5, 96};
    const auto& plan = planner.plan(ids, 8191);
    const std::size_t order[]{2, 4, 1, 3, 5, 6, 0};
    check(std::ranges::equal(plan.destinations(), order));
    check(plan.rows().size() == 6);
    check(plan.rows()[2].id == 2 && plan.rows()[2].first_destination == 2);
    check(plan.rows()[2].destination_count == 2);
    check(plan.rows()[2].codes_offset == 8192 && plan.rows()[2].scales_offset == 256);
    const auto codes = plan.extents(Tensor::codes);
    check(codes.size() == 3);
    check(codes[0].bytes == ByteRange{0, 12288});
    check(codes[0].first_row == 0 && codes[0].row_count == 3);
    check(codes[1].bytes == ByteRange{5 * 4096, 4096});
    check(codes[2].bytes == ByteRange{96 * 4096, 8192});
    check(plan.extents(Tensor::scales).size() == 2);
    check(plan.extents(Tensor::scales)[1].bytes == ByteRange{12288, 4096});
    check(plan.rows().back().scales_offset == 128);
    check(plan.max_extent_bytes() == 12288);

    const auto& bridged = planner.plan(ids, 8192);
    check(bridged.extents(Tensor::codes).size() == 2);
    check(bridged.extents(Tensor::codes)[0].bytes == ByteRange{0, 6 * 4096});
    check(bridged.extents(Tensor::scales).size() == 1);
    check(bridged.rows().back().scales_offset == 97 * 128);
    check(bridged.rows().back().codes_offset == 4096);
    check(planner.plan(ids, UINT64_MAX).max_extent_bytes() == 98 * 4096);

    const RowId sorted[]{2, 2, 2, 3, 4};
    const auto& sorted_plan = planner.plan(sorted);
    check(sorted_plan.rows().size() == 3);
    check(sorted_plan.rows().front().destination_count == 3);
    check(sorted_plan.extents(Tensor::codes).size() == 1);
    const RowId invalid[]{1, 100, 0};
    expect_error<std::out_of_range>([&] { planner.plan(invalid); });
    expect_error<std::length_error>([&] { planner.plan(std::array<RowId, 8>{}); });
    check(sorted_plan.rows().size() == 3 && sorted_plan.destinations().size() == 5);

    const auto& empty = planner.plan({});
    check(empty.rows().empty() && empty.destinations().empty());
    check(empty.max_extent_bytes() == 0 && empty.extents(Tensor::scales).empty());
    check(empty.extents(Tensor::codes).empty());

    CoalescedReadPlanner overlap({137, 96}, 4);
    const RowId shared[]{43, 42, 0, 85};
    const auto& merged = overlap.plan(shared);
    check(merged.extents(Tensor::codes).size() == 1);
    check(merged.extents(Tensor::codes)[0].bytes == ByteRange{0, 12288});
    check(merged.rows()[2].codes_offset == 4128);
    check(merged.rows()[3].codes_offset == 8160);
}
