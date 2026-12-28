// SPDX-License-Identifier: MIT
#include <lockfree_spsc_telemetry/spsc_event_ring.hpp>
#include "check.hpp"

#include <array>
#include <cstdint>
#include <thread>

struct Sample {
    std::uint64_t sequence;
    std::uint64_t inverse;
    std::uint64_t square;
};

int main() {
    constexpr std::uint64_t events = 2'000'000;
    telemetry::SpscEventRing<Sample> ring(1024);
    std::uint64_t retries = 0;
    std::thread producer([&] {
        for (std::uint64_t i = 0; i < events; ++i) {
            const Sample sample{i, ~i, i * i};
            while (!ring.try_emit(sample)) {
                ++retries;
                std::this_thread::yield();
            }
        }
    });

    std::array<Sample, 113> batch;
    std::uint64_t expected = 0;
    while (expected < events) {
        const auto n = ring.try_drain_batch(batch);
        if (n == 0) {
            std::this_thread::yield();
        }
        for (const auto& sample : std::span{batch}.first(n)) {
            CHECK(sample.sequence == expected);
            CHECK(sample.inverse == ~expected);
            CHECK(sample.square == expected * expected);
            ++expected;
        }
    }
    producer.join();
    CHECK(expected == events && ring.try_drain_batch(batch) == 0);
    CHECK(ring.dropped() == retries);
}
