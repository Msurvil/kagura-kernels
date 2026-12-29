#include "check.hpp"
#include "rdtscp_prof/profiler.hpp"

#include <limits>

int main() {
    using Profiler = rdtscp_prof::CycleProfiler<2>;
    Profiler left, right, serial, merged;
    for (auto* worker : {&left, &right, &serial}) {
        CHECK(worker->add_bucket("all") == 0);
        CHECK(worker->add_bucket("part", 0) == 1);
    }
    constexpr auto largest = std::numeric_limits<std::uint64_t>::max();
    for (std::uint64_t i = 0; i < 5001; ++i) {
        auto& worker = (i & 1) ? left : right;
        CHECK(worker.record_ticks(0, largest - i));
        CHECK(worker.record_ticks(1, i * i));
        CHECK(serial.record_ticks(0, largest - i));
        CHECK(serial.record_ticks(1, i * i));
    }
    CHECK(merged.merge(left) && merged.merge(right));
    for (unsigned id : {0u, 1u}) {
        CHECK(*merged.histogram(id) == *serial.histogram(id));
        CHECK(merged.row(id).p99_us == serial.row(id).p99_us);
    }

    Profiler mismatch;
    CHECK(mismatch.add_bucket("all") == 0);
    CHECK(mismatch.record_ticks(0, 1));
    CHECK(!merged.merge(mismatch));
    CHECK(mismatch.add_bucket("part") == 1);
    CHECK(!merged.merge(mismatch));
    CHECK(*merged.histogram(0) == *serial.histogram(0));

    left.reset();
    CHECK(left.record_ticks(1, 8));
    for (int i = 0; i < 63; ++i) {
        CHECK(left.merge(left));
    }
    CHECK(left.histogram(1)->count() == (std::uint64_t{1} << 63));
    CHECK(left.histogram(1)->total() == 0x1p66);
    CHECK(left.histogram(1)->percentile(99) == 8);
    CHECK(left.record_ticks(0, 2));
    CHECK(!left.merge(left));
    CHECK(left.row(0).count == 1);

    rdtscp_prof::HdrHistogram full, power;
    CHECK(power.record(1));
    for (int bit = 0; bit < 64; ++bit) {
        CHECK(full.merge(power));
        if (bit < 63) {
            CHECK(power.merge(power));
        }
    }
    CHECK(full.count() == largest && full.percentile(99) == 1);
    CHECK(!full.record(2) && full.max() == 1);
}
