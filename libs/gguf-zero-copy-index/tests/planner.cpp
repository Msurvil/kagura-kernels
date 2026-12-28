// SPDX-License-Identifier: MIT
#include "verify.hpp"

#include <initializer_list>
#include <limits>

using namespace gguf;
using enum ErrorCode;
using u64 = std::uint64_t;
constexpr u64 largest = (std::numeric_limits<u64>::max)();

namespace {

Plan checked(std::initializer_list<Slice> slices, PlanOptions options = {}) {
    auto result = plan(slices, options);
    CHECK(result);
    verify(slices, options, result.value);
    return std::move(result.value);
}

void fails(std::initializer_list<Slice> slices, PlanOptions options, ErrorCode code) {
    const auto result = plan(slices, options);
    CHECK(!result && result.error.code == code && !result.error.message.empty());
    CHECK(result.value.segments().empty());
}

void boundaries() {
    CHECK(checked({}).segments().empty());
    CHECK(checked({{largest, 0}}).metrics().io_ops == 0);
    const auto one = checked({{4095, 2}});
    CHECK(one.segments()[0].offset == 0 && one.segments()[0].length == 8192);
    CHECK(one.metrics().read_amplification == 4096.0);
    CHECK(checked({{4096, 4096}, {8192, 1}}).metrics().io_ops == 1);
    const std::initializer_list<Slice> pair{{8192, 1}, {2, 1}};
    const auto separate = checked(pair, {.max_gap_bytes = 4095});
    CHECK(separate.metrics().io_ops == 2 && separate.metrics().coalesced_gaps == 0);
    const auto joined = checked(pair, {.max_gap_bytes = 4096, .max_io_bytes = 12288});
    CHECK(joined.metrics().io_ops == 1 && joined.metrics().coalesced_gaps == 1);
    CHECK(joined.metrics().aligned_io_bytes == 12288);
    CHECK(joined.mappings(0).front().offset_within_segment == 8192);
    const auto capped = checked(pair, {.max_gap_bytes = 4096, .max_io_bytes = 12287});
    CHECK(capped.metrics().io_ops == 2 && capped.metrics().aligned_io_bytes == 8192);
    const auto three = checked({{0, 4}, {129, 1}, {257, 1}},
                               {.sector_size = 64, .max_gap_bytes = 64});
    CHECK(three.metrics().coalesced_gaps == 2 && three.metrics().io_ops == 1);
}

void overlaps_and_splits() {
    const auto p = checked({{8200, 4000}, {0, 12000}, {6000, 0}, {0, 12000}, {32, 500}},
                           {.max_io_bytes = 8192});
    CHECK(p.metrics().read_amplification < 1.0 && p.metrics().io_ops == 2);
    CHECK(p.mappings(1).size() == 2 && p.mappings(3).size() == 2);
    CHECK(p.mappings(1)[0].byte_length == 8192 && p.mappings(1)[1].byte_length == 3808);
    CHECK(p.mappings(0).front().offset_within_segment == 8);
    CHECK(p.mappings(2).empty());

    const auto many = checked({{1, 20479}}, {.max_io_bytes = 5000, .max_queue_depth = 2});
    CHECK(many.mappings(0).size() == 5 && many.batch_count() == 3);
    CHECK(many.mappings(0).front().byte_length == 4095 && many.batch(2).size() == 1);
    const auto overlap = checked({{5, 18000}, {17000, 34000}, {4200, 61230}},
                                 {.max_io_bytes = 16384, .max_queue_depth = 1});
    CHECK(overlap.metrics().io_ops == 4 && overlap.metrics().aligned_io_bytes == 65536);
}

void edges() {
    fails({}, {.sector_size = 0}, invalid_options);
    fails({}, {.sector_size = 3}, invalid_options);
    fails({}, {.max_io_bytes = 4095}, invalid_options);
    fails({}, {.max_queue_depth = 0}, invalid_options);
    fails({{largest, 1}}, {}, overflow);
    fails({{largest - 1, 1}}, {}, overflow);
    fails({{0, largest}, {0, 1}}, {.sector_size = 1}, overflow);
    fails({{0, largest}}, {.sector_size = 1}, limit_exceeded);
    fails({{0, 4097}}, {.max_io_bytes = 4096, .max_segments = 1}, limit_exceeded);
    fails({{0, 4097}}, {.max_io_bytes = 4096, .max_mappings = 1}, limit_exceeded);
    const auto exact = checked({{0, largest}}, {.sector_size = 1, .max_io_bytes = largest});
    CHECK(exact.metrics().aligned_io_bytes == largest);
    const auto high = checked({{largest - 8191, 1}});
    CHECK(high.segments().front().offset == largest - 8191);
    const std::array<const Tensor*, 1> missing{nullptr};
    CHECK(plan_tensors(missing).error.code == invalid_value);
    const std::array bad{Slice{12, 5}, Slice{largest, 2}};
    CHECK(plan(bad).error.offset == 1);
}

} // namespace

int main() {
    boundaries();
    overlaps_and_splits();
    edges();
}
