// SPDX-License-Identifier: MIT
#include "report.hpp"
#include "doorbell/cuda.hpp"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace doorbell;

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed (" +
                                 cudaGetErrorString(result) + ")");
    }
}

struct Resources {
    cudaStream_t stream{};
    cudaEvent_t event{};
    DoorbellSlot* host{};
    DoorbellSlot* device{};

    Resources() = default;
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;

    void initialize() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream creation");
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync),
              "event creation");
        void* memory{};
        check(cudaHostAlloc(&memory, sizeof(DoorbellSlot), cudaHostAllocMapped), "host allocation");
        host = std::construct_at(static_cast<DoorbellSlot*>(memory));
        void* alias{};
        check(cudaHostGetDevicePointer(&alias, host, 0), "device mapping");
        device = static_cast<DoorbellSlot*>(alias);
    }

    ~Resources() {
        // Also drain on an early exit before ending the mapped object's lifetime.
        if (stream) cudaStreamSynchronize(stream);
        if (event) cudaEventDestroy(event);
        if (stream) cudaStreamDestroy(stream);
        if (host) {
            std::destroy_at(host);
            cudaFreeHost(host);
        }
    }
};

void run() {
    check(cudaSetDeviceFlags(cudaDeviceMapHost), "enable mapped memory");
    int ordinal{};
    check(cudaGetDevice(&ordinal), "device selection");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, ordinal), "device properties");
    std::cout << "Device " << properties.name << " (sm_" << properties.major
              << properties.minor << ")\n";
    if (!properties.canMapHostMemory) throw std::runtime_error("Mapped memory unavailable");

    Resources mapping;
    mapping.initialize();
    AdaptiveWaiter waiter(*mapping.host, {}, gpu::event_hooks(mapping.event, true));
    LatencyHistogram round_trips;
    constexpr std::uint64_t warmup = 100;
    constexpr std::uint64_t measured = 10'000;
    for (std::uint64_t i = 1; i <= warmup + measured; ++i) {
        if (i == warmup + 1) waiter.reset_diagnostics();
        const auto start = bench::Clock::now();
        check(gpu::launch_publish(mapping.device, i, ~i, mapping.stream), "launch");
        check(cudaEventRecord(mapping.event, mapping.stream), "event record");
        const auto status = waiter.wait_until(i, 100'000);
        const auto elapsed = bench::elapsed_ns(start);
        if (status != WaitStatus::Ready) {
            bench::report(round_trips, waiter);
            throw std::runtime_error("Publication failed at iteration " + std::to_string(i) +
                                     " (wait status " + std::to_string(static_cast<int>(status)) + ")");
        }
        if (mapping.host->payload.load(std::memory_order_relaxed) != ~i) {
            throw std::runtime_error("Payload mismatch at iteration " + std::to_string(i));
        }
        if (i > warmup) round_trips.record(elapsed);
    }
    check(cudaStreamSynchronize(mapping.stream), "final stream synchronization");
    bench::report(round_trips, waiter);
}
} // namespace

int main() {
    try {
        run();
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
