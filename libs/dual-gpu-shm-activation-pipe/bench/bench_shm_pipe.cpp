#include "dual_gpu_shm_activation_pipe.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <unistd.h>
#endif

using dual_gpu_shm::ActivationPipe;
using dual_gpu_shm::PipeConfig;
using dual_gpu_shm::Slot;

namespace {
std::string name() {
#ifdef _WIN32
    return "dgshm_bench_" + std::to_string(::GetCurrentProcessId());
#else
    return "/dgshm_bench_" + std::to_string(::getpid());
#endif
}
}

int main() {
    constexpr std::size_t kBytes = 51U * 1024U;
    constexpr std::size_t kIterations = 100000;
    auto parent = ActivationPipe::create(PipeConfig{name(), kBytes, 2, 100});
    auto child = ActivationPipe::open(PipeConfig{name(), kBytes, 2, 100});
    if (!parent || !child) {
        std::cerr << "could not create benchmark pipe\n";
        return 1;
    }
    std::vector<double> samples;
    samples.reserve(kIterations);
    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < kIterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        Slot out;
        if (parent->acquire_write_slot(out) != dual_gpu_shm::PipeStatus::Ok) return 2;
        std::memset(out.data, static_cast<int>(i), out.size);
        if (parent->commit_slot(out) != dual_gpu_shm::PipeStatus::Ok) return 3;
        Slot in;
        if (child->acquire_read_slot(in) != dual_gpu_shm::PipeStatus::Ok) return 4;
        checksum += std::to_integer<unsigned char>(in.data[0]);
        if (child->release_slot(in) != dual_gpu_shm::PipeStatus::Ok) return 5;
        if (child->acquire_write_slot(out) != dual_gpu_shm::PipeStatus::Ok) return 6;
        std::memset(out.data, static_cast<int>(i ^ 0x5aU), out.size);
        if (child->commit_slot(out) != dual_gpu_shm::PipeStatus::Ok) return 7;
        if (parent->acquire_read_slot(in) != dual_gpu_shm::PipeStatus::Ok) return 8;
        checksum += std::to_integer<unsigned char>(in.data[0]);
        if (parent->release_slot(in) != dual_gpu_shm::PipeStatus::Ok) return 9;
        const auto elapsed = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count();
        samples.push_back(elapsed);
    }
    std::sort(samples.begin(), samples.end());
    const auto percentile = [&](double fraction) {
        const auto index = static_cast<std::size_t>(fraction * static_cast<double>(samples.size() - 1));
        return samples[index];
    };
    std::cout << std::fixed << std::setprecision(3)
              << "bench_shm_pipe iterations=" << kIterations
              << " bytes=" << kBytes
              << " checksum=" << checksum
              << " p50_us=" << percentile(0.50)
              << " p95_us=" << percentile(0.95)
              << " p99_us=" << percentile(0.99) << '\n';
    return 0;
}
