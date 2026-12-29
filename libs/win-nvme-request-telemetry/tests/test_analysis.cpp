#include "check.hpp"
#include "nvme_telemetry/analysis.hpp"

#include <algorithm>
#include <vector>

using namespace nvme_telemetry;

int main() {
    CHECK(analyze({}) == Summary{});
    std::vector<IoRequestRecord> records;
    for (std::uint64_t i = 1; i <= 1000; ++i) {
        const auto start = (std::uint64_t{1} << 63) + i * 20'000;
        auto r = test::request(i, start);
        r.submit_ns = start + i;
        r.first_subblock_done_ns = start + 3 * i;
        r.last_subblock_done_ns = start + 6 * i;
        r.h2d_ready_ns = start + 10 * i;
        records.push_back(r);
    }
    const auto stats = analyze(records);
    CHECK(stats.accepted == 1000 && stats.excluded == 0 && stats.total_bytes == 100'000);
    CHECK(stats.busy_ns == 5'005'000 && stats.span_ns == 19'990'000);
    CHECK(stats.overlap_efficiency == 0);
    constexpr std::array<unsigned, 5> scale{1, 2, 3, 4, 10};
    for (std::size_t i = 0; i < scale.size(); ++i) {
        const auto m = scale[i];
        const LatencyStats exact{m * 500, m * 900, m * 990, m * 999, m * 500.5};
        CHECK(stats.stages[i] == exact);
    }
    std::reverse(records.begin(), records.end());
    CHECK(analyze(records) == stats);

    records = {test::request(1), test::request(2, 20), test::request(3, 30, 5),
               test::request(4, 80, 5)};
    std::array<IoRequestRecord, 5> invalid;
    invalid.fill(test::request(7));
    invalid[0].flags |= IoRequestRecord::cancelled;
    invalid[1].flags |= IoRequestRecord::failed;
    invalid[2].submit_ns = 21;
    invalid[3].subblocks = 0;
    invalid[4].flags = 7;
    CHECK(analyze(invalid).excluded == 5);
    records.insert(records.end(), invalid.begin(), invalid.end());
    const auto mixed = analyze(records);
    CHECK(mixed.accepted == 4 && mixed.excluded == 5 && mixed.total_bytes == 400);
    CHECK(mixed.busy_ns == 80 && mixed.span_ns == 100);
    CHECK(mixed.effective_gbps == 4);
    CHECK(test::close(mixed.overlap_efficiency, 1.0 / 3));
    constexpr LatencyStats mixed_end{20, 40, 40, 40, 30};
    CHECK(mixed.stages.back() == mixed_end);

    records = {test::request(0, test::limit, 0)};
    const auto zero = analyze(records);
    CHECK(zero.accepted == 1 && zero.span_ns == 0 && zero.busy_ns == 0);
    CHECK(zero.overlap_efficiency == 0 && zero.effective_gbps == 0);
    records[0] = test::request(1, 0, 0);
    records[0].h2d_ready_ns = test::limit;
    records.push_back(records[0]);
    const auto wide = analyze(records);
    CHECK(wide.busy_ns == test::limit && wide.span_ns == test::limit);
    CHECK(wide.overlap_efficiency == 0.5);
    CHECK(wide.stages.back().mean_ns == 0x1p64);
    records[1].h2d_ready_ns = 1;
    CHECK(analyze(records).overlap_efficiency == 0x1p-64);
}
