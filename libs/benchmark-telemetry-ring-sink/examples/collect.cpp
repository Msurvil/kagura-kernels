// SPDX-License-Identifier: MIT
#include "telemetry/sink.hpp"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: telemetry_example OUTPUT.json [BASELINE.json]\n";
        return 2;
    }

    // A repeatable synthetic workload. Passing a baseline simulates a slower
    // storage stage and enables automatic reports at shutdown.
    try {
        using namespace telemetry;
        SinkOptions options{argv[1]};
        if (argc == 3) {
            options.baseline = argv[2];
        }
        AsyncSink sink(options);
        for (unsigned i = 0; i < 10'000; ++i) {
            if (!sink.record(stage::d2h, 1400 + i % 200) ||
                !sink.record(stage::nvme, (argc == 3 ? 120'000 : 100'000) + i % 1000) ||
                !sink.record(stage::cpu_moe, 48'000 + i % 500) ||
                !sink.record(stage::engram, 2000 + i % 100) ||
                !sink.record(stage::h2d, 2400 + i % 100) ||
                !sink.record(42, 40 + i % 5)) {
                throw std::runtime_error("record rejected");
            }
        }
        const auto& snapshot = sink.stop();
        std::cout << "Collected " << snapshot.stages.size() << " stages, "
                  << snapshot.dropped << " dropped\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
