#include "check.hpp"
#include "nvme_telemetry/analysis.hpp"
#include "nvme_telemetry/clock.hpp"

using namespace nvme_telemetry;

constexpr bool timestamp_parity() {
    MockClock mock(0, 10);
    IoRequestRecord r{};
    r.request_id = 17;
    r.lane = 0x3456;
    r.layer = 0x789a;
    r.bytes = 100;
    r.subblocks = 4;
    return r.stamp(Stage::enqueue, mock) && r.stamp(Stage::submit, mock) &&
           r.stamp(Stage::first_subblock_done, mock) &&
           r.stamp(Stage::last_subblock_done, mock) && r.stamp(Stage::h2d_ready, mock) &&
           r == test::request(17) && r.succeeded();
}
static_assert(timestamp_parity());

int main() {
    IoRequestRecord r;
    CHECK(!r.succeeded());
    CHECK(!r.stamp_at(Stage::enqueue, 0));
    r.subblocks = 1;
    r.flags = 0x80000000U;
    CHECK(!r.stamp_at(Stage::submit, 0));
    CHECK(!r.stamp_at(static_cast<Stage>(255), 0));
    CHECK(r.stamp_at(Stage::enqueue, 0));
    CHECK(!r.stamp_at(Stage::enqueue, 1));
    CHECK(!r.stamp_at(Stage::first_subblock_done, 1));
    CHECK(r.stamp_at(Stage::submit, 40));
    const auto partial = r;
    CHECK(!r.stamp_at(Stage::first_subblock_done, 39));
    CHECK(r == partial);
    CHECK(!stage_deltas(r));
    CHECK(r.stamp_at(Stage::first_subblock_done, 45));
    CHECK(!r.stamp_at(Stage::last_subblock_done, 44));
    CHECK(r.stamp_at(Stage::last_subblock_done, 45));
    CHECK(!r.stamp_at(Stage::h2d_ready, 44));
    CHECK(r.stamp_at(Stage::h2d_ready, 48));
    CHECK(!r.stamp_at(Stage::h2d_ready, 49));
    CHECK(r.succeeded() && r.flags == 0x8000001fU);
    constexpr StageDeltas deltas{40, 5, 0, 3, 48};
    CHECK(stage_deltas(r) == deltas);
    for (const auto error : {IoRequestRecord::failed, IoRequestRecord::cancelled}) {
        auto bad = partial;
        bad.flags |= error;
        CHECK(!bad.stamp_at(Stage::first_subblock_done, 45));
        bad = r;
        bad.flags |= error;
        CHECK(!bad.succeeded());
        CHECK(!stage_deltas(bad));
    }
    auto reversed = r;
    reversed.submit_ns = 50;
    CHECK(!stage_deltas(reversed));
}
