#include "check.hpp"
#include "../support/allocation_probe.hpp"
#include "nvme_telemetry/telemetry.hpp"

#include <new>

using namespace nvme_telemetry;

int main() {
    const auto baseline = probe::allocations();
    ::operator delete(::operator new(8));
    ::operator delete[](::operator new[](64, std::align_val_t{64}), std::align_val_t{64});
    CHECK(probe::allocations() == baseline + 2);

    IoTelemetryRing ring(128);
    IoTelemetryRing keep(1, OverflowPolicy::drop_newest);
    LatencyHistogram histogram;
    MonotonicClock clock;
    MockClock mock(0, 20);
    const auto start = probe::allocations();
    constexpr unsigned count = 20'000;
    for (unsigned i = 0; i < count; ++i) {
        IoRequestRecord r;
        r.request_id = i;
        r.subblocks = 2;
        r.bytes = 8192;
        CHECK(r.stamp(Stage::enqueue, clock));
        CHECK(r.stamp(Stage::submit, clock));
        CHECK(r.stamp(Stage::first_subblock_done, clock));
        CHECK(r.stamp(Stage::last_subblock_done, clock));
        CHECK(r.stamp(Stage::h2d_ready, clock));
        const auto deltas = stage_deltas(r);
        CHECK(deltas.has_value());
        histogram.add(deltas->back());
        CHECK(mock.now_ns() == i * 20);
        CHECK(ring.try_push(r));
        CHECK(keep.try_push(r) == (i == 0));
    }
    CHECK(histogram.count() == count);
    CHECK(histogram.stats().p999_ns <= histogram.percentile(1000));
    CHECK(ring.overwritten() == count - 128 && keep.dropped() == count - 1);
    CHECK(probe::allocations() == start);
}
