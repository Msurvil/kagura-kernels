// SPDX-License-Identifier: MIT
#include <lockfree_spsc_telemetry/telemetry_collector.hpp>
#include "check.hpp"

#include <array>
#include <chrono>
#include <stdexcept>
#include <thread>

using namespace std::chrono_literals;
using telemetry::HdrHistogram;
using telemetry::TelemetryCollector;
using telemetry::TelemetryEvent;
using Ring = telemetry::SpscEventRing<TelemetryEvent>;

int main() {
    Ring ring(1024);
    HdrHistogram metrics[]{HdrHistogram(1, 1000), HdrHistogram(0, 100)};
    CHECK_THROWS(std::invalid_argument, TelemetryCollector(ring, {}));
    CHECK_THROWS(std::invalid_argument, TelemetryCollector(ring, metrics, 0us));

    {
        TelemetryCollector collector(ring, metrics);
        CHECK_THROWS(std::out_of_range, collector.snapshot(2));
        CHECK(ring.try_emit({0, 36}));
        // Confirm the background consumer makes progress without a flush.
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (collector.snapshot(0).count == 0) {
            CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(1ms);
        }
        CHECK(collector.snapshot(0).mean == 36);
        for (unsigned i = 0; i < 500; ++i) {
            CHECK(ring.try_emit({0, i + 1}));
            CHECK(ring.try_emit({1, i}));
        }
        CHECK(ring.try_emit({2, 42}));
        collector.flush();
        CHECK(collector.snapshot(0).count == 501);
        CHECK(collector.snapshot(1).count == 500 && collector.snapshot(1).clamped_high == 399);
        CHECK(collector.rejected() == 1);
        CHECK(ring.try_emit({1, 3}));
        collector.stop();
        collector.stop();
        collector.flush();
        CHECK(collector.snapshot(1).count == 501);
    }
    {
        // Shutdown must wake a sleeping worker and drain more than one batch.
        TelemetryCollector collector(ring, metrics, 1h);
        for (unsigned i = 0; i < 1024; ++i) {
            CHECK(ring.try_emit({0, 1000}));
        }
    }
    CHECK(metrics[0].count() == 1525 && metrics[0].quantile(0.5) == 1000);
    CHECK(metrics[1].count() == 501 && metrics[1].min() == 0);
    std::array<TelemetryEvent, 1> out;
    CHECK(ring.try_drain_batch(out) == 0 && ring.dropped() == 0);

    std::array<HdrHistogram, 2> defaults{};
    TelemetryCollector sleeping(ring, defaults, 1h);
    for (unsigned round = 1; round <= 4; ++round) {
        for (unsigned i = 0; i < 1024; ++i) {
            CHECK(ring.try_emit({i % 2, i + 1}));
        }
        sleeping.flush();
        CHECK(sleeping.snapshot(0).count == 512 * round);
        CHECK(sleeping.snapshot(1).count == 512 * round);
    }
}
