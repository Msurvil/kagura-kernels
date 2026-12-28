// SPDX-License-Identifier: MIT
#include <lockfree_spsc_telemetry/spsc_event_ring.hpp>
#include "check.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

using Ring = telemetry::SpscEventRing<std::uint64_t>;

int main() {
    CHECK_THROWS(std::invalid_argument, Ring(0));
    CHECK_THROWS(std::invalid_argument, Ring(3));

    Ring ring(4);
    std::array<std::uint64_t, 6> batch{};
    CHECK(ring.capacity() == 4 && ring.try_drain_batch(batch) == 0);
    for (unsigned i = 1; i <= 4; ++i) {
        CHECK(ring.try_emit(i));
    }
    CHECK(ring.try_drain_batch({}) == 0);
    CHECK(!ring.try_emit(100));
    CHECK(ring.try_drain_batch(std::span{batch}.first(3)) == 3);
    CHECK(batch[0] == 1 && batch[1] == 2 && batch[2] == 3);
    for (unsigned i = 5; i <= 7; ++i) {
        CHECK(ring.try_emit(i));
    }
    CHECK(!ring.try_emit(101));
    CHECK(ring.try_drain_batch(batch) == 4);
    CHECK(batch[0] == 4 && batch[1] == 5 && batch[2] == 6 && batch[3] == 7);
    CHECK(ring.try_drain_batch(batch) == 0 && ring.dropped() == 2);

    // Withhold the consumer for entire bursts and account for every attempt.
    Ring slow(1);
    constexpr unsigned attempts = 100'000;
    unsigned accepted = 0;
    for (unsigned i = 0; i < attempts; ++i) {
        const auto ok = slow.try_emit(i);
        CHECK(ok == (i % 100 == 0));
        accepted += static_cast<unsigned>(ok);
        if (i % 100 == 99) {
            CHECK(slow.try_drain_batch(batch) == 1 && batch[0] == i - 99);
        }
    }
    CHECK(accepted == 1000 && slow.dropped() == attempts - accepted);
}
