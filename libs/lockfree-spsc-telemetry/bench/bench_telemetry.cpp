// SPDX-License-Identifier: MIT
#include <lockfree_spsc_telemetry/telemetry_collector.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <latch>
#include <random>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
using Event = telemetry::TelemetryEvent;
using Ring = telemetry::SpscEventRing<Event>;
using telemetry::HdrHistogram;

constexpr std::size_t block_size = 4096;
constexpr std::size_t repeats = 2048;
constexpr std::size_t events = block_size * repeats;
using Block = std::array<Event, block_size>;

void require(bool condition) {
    if (!condition) {
        std::cerr << "benchmark validation failed\n";
        std::abort();
    }
}

double ns_per_event(Clock::duration time) {
    return std::chrono::duration<double, std::nano>(time).count() / events;
}

// Observe the entire distribution and running statistics outside the timed
// interval so the optimizer must retain the updates performed by record().
void verify_histogram(const HdrHistogram& histogram, const Block& input) {
    HdrHistogram reference;
    for (const auto& event : input) {
        reference.record(event.value);
    }
    auto expected = reference.summary();
    expected.count *= repeats;
    require(histogram.summary() == expected);
}

double record_latency(const Block& input) {
    HdrHistogram histogram;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < repeats; ++i) {
        for (const auto& event : input) {
            histogram.record(event.value);
        }
    }
    const auto elapsed = Clock::now() - start;
    verify_histogram(histogram, input);
    return ns_per_event(elapsed);
}

double emit_latency(const Block& input) {
    Ring ring(block_size);
    Block drained;
    Clock::duration elapsed{};
    for (std::size_t i = 0; i < repeats; ++i) {
        const auto start = Clock::now();
        for (const auto& event : input) {
            require(ring.try_emit(event));
        }
        elapsed += Clock::now() - start;
        // Exclude drain and verification from producer-only timing.
        require(ring.try_drain_batch(drained) == block_size);
        for (std::size_t j = 0; j < block_size; ++j) {
            require(drained[j].metric == input[j].metric && drained[j].value == input[j].value);
        }
    }
    return ns_per_event(elapsed);
}

void produce(Ring& ring, const Block& input) {
    for (std::size_t i = 0; i < repeats; ++i) {
        for (const auto& event : input) {
            while (!ring.try_emit(event)) {
                std::this_thread::yield();
            }
        }
    }
}

double ring_throughput(const Block& input) {
    Ring ring(16384);
    std::latch ready(1);
    std::uint64_t sum = 0;
    std::thread consumer([&] {
        std::array<Event, 256> batch;
        ready.count_down();
        for (std::size_t seen = 0; seen < events;) {
            const auto n = ring.try_drain_batch(batch);
            if (n == 0) {
                std::this_thread::yield();
            }
            for (std::size_t i = 0; i < n; ++i) {
                sum += batch[i].value;
            }
            seen += n;
        }
    });
    ready.wait();
    const auto start = Clock::now();
    produce(ring, input);
    consumer.join();
    const auto elapsed = Clock::now() - start;
    std::uint64_t expected = 0;
    for (const auto& event : input) {
        expected += event.value;
    }
    require(sum == expected * repeats);
    return 1000.0 / ns_per_event(elapsed);
}

double collector_throughput(const Block& input) {
    Ring ring(16384);
    HdrHistogram metrics[1];
    telemetry::TelemetryCollector collector(ring, metrics);
    const auto start = Clock::now();
    produce(ring, input);
    collector.stop();
    const auto elapsed = Clock::now() - start;
    verify_histogram(metrics[0], input);
    return 1000.0 / ns_per_event(elapsed);
}

double median(double (*measure)(const Block&), const Block& input) {
    measure(input); // warm up
    std::array<double, 7> samples;
    for (auto& sample : samples) {
        sample = measure(input);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main() {
    Block input;
    std::mt19937_64 random(715);
    for (auto& event : input) {
        const auto scale = std::uint64_t{1} << (random() % 35);
        event = {0, scale + random() % scale};
    }
    std::cout << std::fixed << std::setprecision(2)
              << "Median of 7 runs, " << events << " events/run\n"
              << "record               " << median(record_latency, input) << " ns/op\n"
              << "try_emit             " << median(emit_latency, input) << " ns/op\n"
              << "ring + checksum      " << median(ring_throughput, input) << " M events/s\n"
              << "ring + collector     " << median(collector_throughput, input) << " M events/s\n";
}
