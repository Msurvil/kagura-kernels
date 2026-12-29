#include "check.hpp"
#include "nvme_telemetry/ring.hpp"

#include <stdexcept>

using namespace nvme_telemetry;

int main() {
    test::expect_throw<std::invalid_argument>([] { IoTelemetryRing ring(0); });
    for (const auto capacity : {1u, 3u, 16u, 257u}) {
        IoTelemetryRing ring(capacity);
        CHECK(ring.capacity() == capacity);
        CHECK(ring.snapshot().empty());
        CHECK(ring.drain().empty());
        const auto count = capacity * 9u + 2;
        for (unsigned i = 0; i < count; ++i) {
            CHECK(ring.try_push(test::request(i, i)));
        }
        auto copy = ring.snapshot();
        CHECK(copy.size() == capacity);
        CHECK(reinterpret_cast<std::uintptr_t>(copy.data()) % 64 == 0);
        CHECK(ring.overwritten() == count - capacity && ring.dropped() == 0);
        for (unsigned i = 0; i < capacity; ++i) {
            const auto id = count - capacity + i;
            CHECK(copy[i] == test::request(id, id));
        }
        CHECK(copy == ring.snapshot());
        CHECK(copy == ring.drain());
        CHECK(ring.drain().empty());
        CHECK(ring.try_push({}));
        CHECK(ring.drain().front() == IoRequestRecord{});
        CHECK(ring.overwritten() == count - capacity);

        IoTelemetryRing keep(capacity, OverflowPolicy::drop_newest);
        for (unsigned round = 0; round < 3; ++round) {
            for (unsigned i = 0; i < count; ++i) {
                CHECK(keep.try_push(test::request(i)) == (i < capacity));
            }
            CHECK(keep.overwritten() == 0);
            CHECK(keep.dropped() == (round + 1u) * (count - capacity));
            copy = keep.drain();
            CHECK(copy.size() == capacity);
            for (unsigned i = 0; i < capacity; ++i) CHECK(copy[i] == test::request(i));
        }
    }
}
