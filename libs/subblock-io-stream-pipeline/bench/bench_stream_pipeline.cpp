// SPDX-License-Identifier: MIT
#include "subblock/simulator.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace {
using namespace subblock;
constexpr std::size_t mib = 1024 * 1024;
constexpr std::size_t trials = 1000;
struct alignas(sector_bytes) Batch {
    std::array<std::byte, 28 * mib> bytes;
};

struct Samples {
    std::array<std::uint64_t, trials> totals{};
    std::uint64_t elapsed = 0;
    double overlap = 0;

    void add(std::size_t index, Timing timing) {
        totals[index] = timing.total_ns;
        elapsed += timing.total_ns;
        overlap += timing.overlap_percent();
    }

    void report(const char* policy, std::size_t bytes, std::size_t depth) {
        std::sort(totals.begin(), totals.end());
        const auto percentile = [&](std::size_t p) {
            return static_cast<double>(totals[(p * trials + 99) / 100 - 1]) / 1e6;
        };
        const auto throughput = static_cast<double>(bytes) * trials / static_cast<double>(elapsed);
        std::printf("%5.1f %3zu  %-15s %8.3f %8.3f %8.3f %8.2f%% %7.3f\n",
                    static_cast<double>(bytes) / mib, depth, policy, percentile(50),
                    percentile(95), percentile(99), overlap / trials, throughput);
    }
};

void compare(std::span<std::byte> destination, std::size_t depth) {
    StreamPipeline pipeline{SubblockPlanner{default_chunk_bytes, depth}};
    SimulatedEngine device{depth};
    Request request{1, 0, destination};
    Samples batch, stream;
    for (std::size_t i = 0; i < trials; ++i) {
        auto trial = [&](bool streaming) {
            device.reset(i + 1);
            const bool ok = pipeline.run(device, {&request, 1}, [&](ChunkEvent event) noexcept {
                if (streaming) {
                    device.transfer(event.bytes.size());
                }
            });
            if (!ok || request.result.bytes_ready != destination.size()) {
                std::abort();
            }
            if (!streaming) {
                device.transfer(destination.size());
            }
            return device.timing();
        };
        const auto baseline = trial(false);
        const auto streamed = trial(true);
        if (baseline.read_ns != streamed.read_ns) {
            std::abort();
        }
        batch.add(i, baseline);
        stream.add(i, streamed);
    }
    batch.report("Batch-Wait", destination.size(), depth);
    stream.report("Chunk-Streaming", destination.size(), depth);
}
} // namespace

int main() {
    auto batch = std::make_unique_for_overwrite<Batch>();
    std::printf("Simulated NVMe -> H2D, 512 KiB chunks, %zu paired trials, latency in ms\n", trials);
    std::puts("  MiB  QD  Policy               p50      p95      p99   Overlap    GB/s");
    for (std::size_t bytes : {66 * mib / 10, 28 * mib}) {
        for (std::size_t depth : {12u, 16u}) {
            compare({batch->bytes.data(), bytes}, depth);
        }
    }
}
