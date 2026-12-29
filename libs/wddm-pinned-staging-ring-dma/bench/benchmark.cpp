// SPDX-License-Identifier: MIT
#include <wddm/staging_ring.hpp>
#ifdef WDDM_BENCH_CUDA
#include <wddm/cuda_ring.hpp>
#include "../tools/cuda_support.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

using Bytes = std::vector<std::byte>;
using Clock = std::chrono::steady_clock;
constexpr std::size_t mib = 1024 * 1024;

struct Workload {
    std::size_t count;
    std::size_t chunk_bytes;
};

struct Result {
    double gb_per_second;
    double batch_us;
    double latency_us;
    std::size_t copies;
};

template<std::size_t N>
double median(std::array<double, N> values) {
    std::sort(values.begin(), values.end());
    return values[N / 2];
}

Result measure(wddm::Ring& ring, std::span<const wddm::Chunk> batch, std::size_t bytes) {
    for (int i = 0; i < 8; ++i) {
        (void)ring.submit(batch);
    }
    ring.drain();

    const auto copies = ring.config().coalesce ? std::size_t{1} : batch.size();
    const auto iterations = 64 * mib / bytes;
    std::array<double, 7> pipeline{};
    for (auto& us : pipeline) {
        const auto before = ring.statistics();
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            (void)ring.submit(batch);
        }
        ring.drain();
        const auto elapsed = Clock::now() - start;
        us = std::chrono::duration<double, std::micro>(elapsed).count() /
             static_cast<double>(iterations);
        const auto after = ring.statistics();
        if (after.copies - before.copies != iterations * copies ||
            after.bytes - before.bytes != iterations * bytes ||
            after.submissions - before.submissions != iterations) {
            throw std::runtime_error("incorrect measured workload");
        }
    }

    std::array<double, 51> latency{};
    for (auto& us : latency) {
        const auto start = Clock::now();
        ring.wait(ring.submit(batch));
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    const auto batch_us = median(pipeline);
    return {static_cast<double>(bytes) / (batch_us * 1000.0), batch_us, median(latency), copies};
}

std::span<std::byte> aligned_buffer(Bytes& backing, std::size_t bytes) {
    backing.resize(bytes + wddm::slot_alignment - 1);
    void* begin = backing.data();
    auto capacity = backing.size();
    auto* aligned = std::align(wddm::slot_alignment, bytes, begin, capacity);
    return {static_cast<std::byte*>(aligned), bytes};
}

void run(Workload shape) {
    const auto [count, chunk_bytes] = shape;
    const auto bytes = count * chunk_bytes;
    Bytes sources, destination, expected(bytes);
    auto scattered = aligned_buffer(sources, bytes + 64 * count);
    auto actual = aligned_buffer(destination, bytes);
    std::vector<wddm::Chunk> batch;
    for (std::size_t i = 0; i < count; ++i) {
        auto* begin = scattered.data() + (count - i - 1) * (chunk_bytes + 64);
        for (std::size_t j = 0; j < chunk_bytes; ++j) {
            begin[j] = static_cast<std::byte>((i * 53 + j * 17 + j / 256) & 255);
        }
        batch.push_back({{begin, chunk_bytes}, i * chunk_bytes});
    }
    wddm::reference_copy(expected, batch);
#ifdef WDDM_BENCH_CUDA
    gpu::Buffer device(bytes);
#endif
    // Reuse the input and destination addresses for each comparison.
    auto run_mode = [&](std::string_view mode) {
        std::fill(actual.begin(), actual.end(), std::byte{0});
        const wddm::Config config{3, bytes, count, mode != "unmerged"};
#ifdef WDDM_BENCH_CUDA
        gpu::check(cudaMemset(device.data, 0, bytes));
        gpu::check(cudaDeviceSynchronize());
        wddm::CudaRing ring(device.data, bytes, config);
        if (mode == "graph") {
            ring.capture(batch);
        }
#else
        wddm::HostRing ring(actual, config);
#endif
        const auto result = measure(ring, batch, bytes);
#ifdef WDDM_BENCH_CUDA
        if (mode == "graph" && ring.graph_launches() != ring.statistics().submissions) {
            throw std::runtime_error("graph replay missing");
        }
        gpu::check(cudaMemcpy(actual.data(), device.data, bytes, cudaMemcpyDeviceToHost));
#endif
        if (!std::equal(actual.begin(), actual.end(), expected.begin())) {
            throw std::runtime_error("benchmark data mismatch");
        }
        std::cout << std::setw(6) << count << std::setw(10) << chunk_bytes
                  << std::setw(12) << mode << std::setw(9) << result.copies
                  << std::fixed << std::setprecision(2)
                  << std::setw(10) << result.gb_per_second << std::setw(13) << result.batch_us
                  << std::setw(13) << result.latency_us << '\n';
    };
    run_mode("unmerged");
    run_mode("merged");
#ifdef WDDM_BENCH_CUDA
    run_mode("graph");
#endif
}

} // namespace

int main() try {
#ifdef WDDM_BENCH_CUDA
    if (!gpu::select_device()) {
        return 77;
    }
    std::cout << "CUDA H2D including host staging and fence completion\n";
#else
    std::cout << "CPU simulation including staging and deferred host copies (no PCIe)\n";
#endif
    std::cout << "chunks   bytes/ea        mode   copies      GB/s     us/batch   us/latency\n";
    for (Workload shape : {Workload{256, 512}, Workload{32, 64 * 1024}, Workload{8, 512 * 1024}}) {
        run(shape);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
