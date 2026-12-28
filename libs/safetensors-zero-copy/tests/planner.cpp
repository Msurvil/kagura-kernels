// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "fixture.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

using namespace safetensors;

namespace {
constexpr auto sector = sector_size;
using E = ErrorCode;
using R = ByteRange;

void examples() {
    const std::array requests{R{8194, 8200}, R{5, 6}, R{4090, 4100}, R{5, 6}, R{7, 7}};
    const auto plan = success(plan_reads(requests, 8201, {.max_io_bytes = sector}));
    CHECK(plan.segments == std::vector<Segment>{
        {0, 4096, 4096}, {4096, 4096, 4096}, {8192, 4096, 9}});
    CHECK(plan.slices == std::vector<Slice>{
        {0, 2, 2, 0, 6}, {1, 0, 5, 0, 1}, {2, 0, 4090, 0, 6},
        {2, 1, 0, 6, 4}, {3, 0, 5, 0, 1}});
    CHECK(plan.stats.requested_bytes == 18);
    CHECK(plan.stats.unique_bytes == 17);
    CHECK(plan.stats.io_bytes == 3 * sector);
    CHECK(plan.stats.amplification() == 12288.0 / 17.0);

    const std::array sparse{R{0, 1}, R{2 * sector, 2 * sector + 1}, R{3 * sector, 4 * sector}};
    const auto separate = success(plan_reads(sparse, sector * 4, {.max_gap_bytes = sector - 1}));
    CHECK(separate.segments == std::vector<Segment>{{0, sector, sector}, {2 * sector, 2 * sector, 2 * sector}});
    const auto merged = success(plan_reads(sparse, 4 * sector, {.max_gap_bytes = sector}));
    CHECK(merged.segments == std::vector<Segment>{{0, sector * 4, sector * 4}});
    CHECK(merged.slices[1] == Slice{1, 0, sector * 2, 0, 1});
    // A gap with no room left for useful data must not pad the preceding I/O.
    const auto capped = success(plan_reads(sparse, sector * 4, {sector, 2 * sector}));
    CHECK(capped.segments == separate.segments);
    CHECK(capped.slices == separate.slices);
    const auto split = success(plan_reads(sparse, sector * 4, {sector, 3 * sector}));
    CHECK(split.segments == std::vector<Segment>{
        {0, 3 * sector, 3 * sector}, {3 * sector, sector, sector}});
    CHECK(success(plan_reads({}, 0)).stats.amplification() == 0);
    const auto empty = success(plan_reads(std::array{R{77, 77}}, 77));
    CHECK(empty.segments.empty() && empty.slices.empty() && !empty.stats.io_bytes);
}

void names_and_content() {
    const auto bytes = fixture::Builder()
        .tensor("a", DType::I8, {3}).tensor("b", DType::F16, {5000})
        .tensor("empty", DType::BOOL, {0}).finish();
    const auto file = success(parse(bytes));
    const std::array<std::string_view, 4> names{"b", "empty", "a", "b"};
    const auto plan = success(plan_tensors(file, names, {.max_io_bytes = sector}));
    CHECK(plan.segments.size() == 3);
    CHECK(plan.slices.size() == 7);
    CHECK(plan.stats.unique_bytes == 10003 && plan.stats.requested_bytes == 20003);
    std::array<fixture::Bytes, names.size()> outputs;
    for (const auto& slice : plan.slices) {
        const auto& seg = plan.segments.at(slice.segment_index);
        const auto read = std::span(bytes).subspan(static_cast<std::size_t>(seg.offset),
                                                   static_cast<std::size_t>(seg.valid_bytes));
        const auto part = read.subspan(static_cast<std::size_t>(slice.offset_in_segment),
                                       static_cast<std::size_t>(slice.size));
        auto& out = outputs.at(slice.request_index);
        CHECK(slice.offset_in_request == out.size());
        out.insert(out.end(), part.begin(), part.end());
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto expected = file.find(names[i])->bytes;
        CHECK(std::equal(expected.begin(), expected.end(), outputs[i].begin(), outputs[i].end()));
    }
    const std::array<std::string_view, 2> bad{"a", "missing"};
    CHECK(failure(plan_tensors(file, bad), E::unknown_tensor).position == 1);
}

void limits() {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    constexpr auto aligned = max - (sector - 1);
    failure(plan_reads({}, 0, {.max_io_bytes = 0}), E::invalid_options);
    failure(plan_reads({}, 0, {.max_io_bytes = 4097}), E::invalid_options);
    failure(plan_reads(std::array{R{2, 1}}, 2), E::invalid_range);
    CHECK(failure(plan_reads(std::array{R{0, 0}, R{0, 2}}, 1), E::out_of_bounds).position == 1);
    failure(plan_reads(std::array{R{2, 2}}, 1), E::out_of_bounds);
    failure(plan_reads(std::array{R{0, max}}, max), E::size_overflow);
    failure(plan_reads(std::array{R{0, aligned}, R{0, sector}}, max), E::size_overflow);
    failure(plan_reads(std::array{R{0, aligned}}, max), E::limit_exceeded);
    failure(plan_reads(std::array{R{0, 8192}}, 8192, {.max_io_bytes = sector, .max_segments = 1}),
            E::limit_exceeded);
    failure(plan_reads(std::array{R{2, 3}}, 3, {.max_slices = 0}), E::limit_exceeded);
    failure(plan_reads(std::array{R{1, 8192}, R{1, 8192}}, 8192,
                       {.max_io_bytes = sector, .max_slices = 3}), E::limit_exceeded);
    const auto big = success(plan_reads(std::array{R{0, aligned}}, max, {max, aligned}));
    CHECK(big.segments == std::vector<Segment>{{0, aligned, aligned}});
    const auto tail = success(plan_reads(std::array{R{aligned - 1, aligned}, R{max, max}}, max));
    CHECK(tail.segments == std::vector<Segment>{{aligned - sector, sector, sector}});
}

void randomized() {
    std::mt19937 rng(2026);
    for (unsigned trial = 0; trial < 1000; ++trial) {
        const auto file_size = 1u + rng() % 65536u;
        const PlanOptions options{rng() % (sector * 3), (1 + rng() % 5) * sector};
        std::vector<R> requests(rng() % 32);
        std::vector<bool> covered(file_size);
        std::uint64_t requested = 0;
        for (auto& r : requests) {
            r.begin = rng() % (file_size + 1);
            r.end = std::min<std::uint64_t>(file_size, r.begin + rng() % 9000u);
            requested += r.end - r.begin;
            for (auto i = r.begin; i < r.end; ++i) covered[static_cast<std::size_t>(i)] = true;
        }
        const auto plan = success(plan_reads(requests, file_size, options));
        std::uint64_t io_bytes = 0;
        std::vector<bool> used(plan.segments.size());
        for (const auto& seg : plan.segments) {
            CHECK(seg.offset % sector == 0 && seg.size % sector == 0);
            CHECK(seg.size > 0 && seg.size <= options.max_io_bytes);
            CHECK(seg.offset < file_size);
            CHECK(seg.valid_bytes == std::min(seg.size, file_size - seg.offset));
            io_bytes += seg.size;
        }
        for (std::size_t i = 1; i < plan.segments.size(); ++i) {
            const auto& prev = plan.segments[i - 1];
            CHECK(prev.offset + prev.size <= plan.segments[i].offset);
        }
        std::vector<std::uint64_t> copied(requests.size());
        std::size_t last_request = 0;
        for (const auto& slice : plan.slices) {
            const auto i = slice.request_index;
            CHECK(i >= last_request);
            last_request = i;
            const auto& r = requests.at(i);
            const auto& seg = plan.segments.at(slice.segment_index);
            used[slice.segment_index] = true;
            CHECK(slice.size && slice.offset_in_segment + slice.size <= seg.valid_bytes);
            CHECK(copied[i] == slice.offset_in_request);
            CHECK(seg.offset + slice.offset_in_segment == r.begin + copied[i]);
            copied[i] += slice.size;
        }
        CHECK(std::find(used.begin(), used.end(), false) == used.end());
        for (std::size_t i = 0; i < requests.size(); ++i)
            CHECK(copied[i] == requests[i].end - requests[i].begin);
        const auto distinct = static_cast<std::uint64_t>(std::count(covered.begin(), covered.end(), true));
        CHECK(plan.stats.requested_bytes == requested);
        CHECK(plan.stats.unique_bytes == distinct);
        CHECK(plan.stats.io_bytes == io_bytes && io_bytes >= distinct);
    }
}
} // namespace

int main() {
    examples();
    names_and_content();
    limits();
    randomized();
}
