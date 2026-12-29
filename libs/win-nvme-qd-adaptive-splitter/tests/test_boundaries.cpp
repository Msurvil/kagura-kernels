#include "check.hpp"
#include "nvme/plan.hpp"

#include <limits>

using namespace nvme;

constexpr auto limit = std::numeric_limits<std::uint64_t>::max();

int main() {
    constexpr auto s = sector_bytes;
    constexpr auto aligned_end = limit - (s - 1);
    ReadPlan plan;
    const ReadPlanBuilder builder;
    auto single = [&](ReadSpan request, std::uint64_t size = limit, Settings settings = {}) {
        return builder.build(std::span(&request, 1), size, settings, plan);
    };
    CHECK(single({0, aligned_end}) == PlanError::none);
    CHECK(plan.physical_bytes() == aligned_end);
    CHECK(plan.command_count() == aligned_end / plan.settings().split_bytes + 1);
    const auto last = *plan.command(plan.command_count() - 1);
    CHECK(last.offset + last.length == aligned_end);
    CHECK(plan.for_each_mapping(plan.command_count() - 1, [&](Mapping m) {
        CHECK(m.destination_offset == last.offset && m.length == last.length);
    }));
    CHECK(!plan.command(plan.command_count()) && !plan.command(limit));
    CHECK(!plan.for_each_mapping(limit, [](Mapping) { CHECK(false); }));
    CHECK(single({aligned_end - 1, 1}) == PlanError::none);
    CHECK(plan.command(0)->offset == aligned_end - s);

    CHECK(single({limit - 2, 4}) == PlanError::out_of_bounds);
    CHECK(plan.command_count() == 0 && plan.request_count() == 0 && plan.physical_bytes() == 0);
    CHECK(single({limit, 1}) == PlanError::out_of_bounds);
    CHECK(single({limit - 1, 1}) == PlanError::incomplete_sector);
    CHECK(single({0, s + 1}, s + 1) == PlanError::incomplete_sector);
    CHECK(single({s - 1, 1}, s + 1) == PlanError::none);
    CHECK(single({s, 1}, s) == PlanError::out_of_bounds);
    CHECK(single({1, 0}, 0) == PlanError::out_of_bounds);
    CHECK(single({limit, 0}) == PlanError::none && !plan.command_count());
    CHECK(builder.build({}, 0, {}, plan) == PlanError::none);
    CHECK(plan.accepts({}) && plan.max_command_bytes() == 0);
    CHECK(ReadPlanBuilder(1).build({}, 0, {}, plan) == PlanError::unaligned_gap);
    for (auto bad : {Settings{7, 128 * kib}, Settings{25, 256 * kib},
                     Settings{12, 0}, Settings{12, 384 * kib}}) {
        CHECK(single({0, s}, s, bad) == PlanError::invalid_settings);
    }

    std::array<ReadSpan, max_requests + 1> many{};
    many.fill({0, s});
    CHECK(builder.build(many, s, {}, plan) == PlanError::too_many_requests);
    CHECK(builder.build(std::span(many).first(max_requests), s, {}, plan) == PlanError::none);
    CHECK(plan.command_count() == 1 && plan.request_count() == max_requests);

    // Reject a bad last buffer before writing anything to a valid first one.
    const ReadSpan pair[]{{0, s}, {0, s}};
    CHECK(builder.build(pair, s, {}, plan) == PlanError::none);
    std::array<std::byte, s> data{}, first{}, second{};
    data.fill(std::byte{99});
    std::array<Buffer, 2> outputs{first, Buffer(second).first(s - 1)};
    CHECK(!plan.scatter(0, data, outputs));
    CHECK(!plan.scatter(0, data, std::span(outputs).first(1)));
    outputs[1] = second;
    CHECK(!plan.scatter(0, Buffer(data).first(s - 1), outputs));
    CHECK(!plan.scatter(1, data, outputs));
    CHECK(first.front() == std::byte{} && second.back() == std::byte{});
    CHECK(plan.scatter(0, data, outputs) && first == data && second == data);
}
