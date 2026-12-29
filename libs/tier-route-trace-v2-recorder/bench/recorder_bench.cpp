#include "tier_route_trace/trv2.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <vector>

using namespace tier_route_trace;

int main() {
    constexpr std::uint64_t event_count = 200000;
    constexpr std::size_t top_k = 4;
    Metadata metadata{32, 128, static_cast<std::uint16_t>(top_k), 0};
    MemorySink sink;
    TraceRecorder recorder(metadata, sink, 1u << 18, 4096);
    const std::uint32_t ids[top_k] = {3, 17, 42, 91};
    const float weights[top_k] = {0.52f, 0.24f, 0.16f, 0.08f};
    std::vector<std::uint64_t> latency;
    latency.reserve(event_count);
    const auto start = std::chrono::steady_clock::now();
    for (std::uint64_t i = 0; i < event_count; ++i) {
        const auto before = std::chrono::steady_clock::now();
        recorder.record_event((i & 1u) ? Phase::decode : Phase::prefill,
                              static_cast<std::uint32_t>(i / 32), static_cast<std::uint32_t>(i % 32),
                              static_cast<std::uint32_t>(i), ids, weights);
        const auto after = std::chrono::steady_clock::now();
        latency.push_back(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(after - before).count()));
    }
    recorder.stop();
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::sort(latency.begin(), latency.end());
    const auto p50 = latency[latency.size() / 2];
    const auto p99 = latency[(latency.size() * 99) / 100];
    const double events_per_second = static_cast<double>(event_count) / elapsed;
    const double compressed_bytes_per_event = static_cast<double>(sink.data().size()) / event_count;
    const double raw_bytes_per_event = 1.0 + 12.0 + top_k * 6.0;
    std::cout << "events=" << event_count << "\n"
              << "events/sec=" << events_per_second << "\n"
              << "raw_MB/sec=" << (event_count * raw_bytes_per_event / (1024.0 * 1024.0)) / elapsed << "\n"
              << "compressed_MB/sec=" << (sink.data().size() / (1024.0 * 1024.0)) / elapsed << "\n"
              << "raw_bytes/event=" << raw_bytes_per_event << "\n"
              << "compressed_bytes/event=" << compressed_bytes_per_event << "\n"
              << "record_event_p50_ns=" << p50 << "\n"
              << "record_event_p99_ns=" << p99 << "\n"
              << "dropped=" << recorder.dropped_events() << "\n";
    return recorder.dropped_events() == 0 ? 0 : 1;
}
