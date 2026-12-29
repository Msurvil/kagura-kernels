#include "check.hpp"
#include "nvme/plan.hpp"

using namespace nvme;

int main() {
    constexpr auto s = sector_bytes;
    const ReadSpan requests[]{{5 * s + 7, 45}, {2 * s - 64, 64}, {2 * s, 2 * s},
                              {5 * s + 4, 40}, {6 * s, 0}, {2 * s, 2 * s}};
    ReadPlan plan;
    CHECK(ReadPlanBuilder().build(requests, 6 * s, {}, plan) == PlanError::none);
    CHECK(plan.command_count() == 2);
    CHECK(plan.physical_bytes() == 4 * s);
    CHECK(plan.command(0)->offset == s && plan.command(0)->length == 3 * s);
    CHECK(plan.command(1)->offset == 5 * s && plan.command(1)->length == s);

    CHECK(ReadPlanBuilder(s).build(requests, 6 * s, {}, plan) == PlanError::none);
    CHECK(plan.request_count() == 6 && plan.command_count() == 1);
    CHECK(plan.command(0)->offset == s && plan.command(0)->length == 5 * s);
    std::array<unsigned, 6> hits{};
    CHECK(plan.for_each_mapping(0, [&](Mapping m) {
        CHECK(m.destination_offset == 0);
        CHECK(m.command_offset == requests[m.request_index].offset - s);
        CHECK(m.length == requests[m.request_index].length);
        ++hits[m.request_index];
    }));
    for (std::size_t i = 0; i < hits.size(); ++i) CHECK(hits[i] == (i != 4));

    // Even a very permissive gap cannot consume a whole empty command.
    const ReadSpan distant[]{{0, s}, {128 * kib, s}};
    CHECK(ReadPlanBuilder(1024 * kib).build(distant, 256 * kib, {8, 128 * kib}, plan) == PlanError::none);
    CHECK(plan.command_count() == 2 && plan.physical_bytes() == 2 * s);

    constexpr ReadSpan slab[]{{s, 4096 * kib}};
    for (unsigned qd = min_qd; qd <= max_qd; ++qd) {
        CHECK(ReadPlanBuilder().build(slab, s + slab[0].length, {qd, 1024 * kib}, plan) == PlanError::none);
        CHECK(plan.command_count() == qd);
        auto cursor = slab[0].offset;
        for (unsigned i = 0; i < qd; ++i) {
            const auto cmd = *plan.command(i);
            CHECK(cmd.offset == cursor && cmd.length % s == 0);
            CHECK(cmd.length > 0 && cmd.length <= 1024 * kib);
            cursor += cmd.length;
        }
        CHECK(cursor == s + slab[0].length);
    }
    CHECK(ReadPlanBuilder().build(slab, s + slab[0].length, {8, 128 * kib}, plan) == PlanError::none);
    CHECK(plan.command_count() == 32 && plan.max_command_bytes() == 128 * kib);

    std::array<ReadSpan, 11> fragmented{};
    for (std::size_t i = 0; i < fragmented.size(); ++i) fragmented[i] = {i * 512 * kib, 256 * kib};
    CHECK(ReadPlanBuilder().build(fragmented, 6 * 1024 * kib, {}, plan) == PlanError::none);
    CHECK(plan.command_count() == 16);
    CHECK(plan.command(9)->length == 128 * kib && plan.command(10)->length == 256 * kib);
}
