// SPDX-License-Identifier: MIT
#include "telemetry/sink.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t records = 1u << 20;
constexpr std::size_t trials = 11;

double measure(const std::filesystem::path& output) {
    using namespace std::chrono_literals;
    // Size for a full burst, even if the consumer gets no CPU time. The
    // background thread is live. Construction, join and file I/O are untimed.
    telemetry::AsyncSink sink({output, records, 1h});
    std::size_t accepted = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < records; ++i) {
        accepted += sink.record(telemetry::stage::cpu_moe, 10'000 + (i & 4095));
    }
    const auto elapsed = Clock::now() - start;
    const auto& snapshot = sink.stop();
    if (accepted != records || snapshot.dropped != 0 ||
        snapshot.stages.at(telemetry::stage::cpu_moe).count() != records) {
        throw std::runtime_error("benchmark lost events");
    }
    return std::chrono::duration<double, std::nano>(elapsed).count() / records;
}
} // namespace

int main() {
    namespace fs = std::filesystem;
    try {
        const fs::path dir = "telemetry-bench-" + std::to_string(Clock::now().time_since_epoch().count());
        if (!fs::create_directory(dir)) {
            throw std::runtime_error("benchmark output directory exists");
        }
        const auto output = dir / "snapshot.json";
        measure(output); // warm-up
        std::array<double, trials> samples{};
        for (auto& ns : samples) {
            ns = measure(output);
        }
        fs::remove(output);
        fs::remove(dir);
        std::sort(samples.begin(), samples.end());
        const auto median = samples[trials / 2];
        std::cout << std::fixed << std::setprecision(3)
                  << "AsyncSink::record with live consumer, " << trials << " x " << records
                  << " records, 0 dropped\n"
                  << "ns/record median=" << median << " min=" << samples.front()
                  << " max=" << samples.back() << " target=<15 "
                  << (median < 15.0 ? "PASS" : "MISS") << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
