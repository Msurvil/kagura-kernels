// SPDX-License-Identifier: MIT
#include <nvfp4/nvfp4.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace nvfp4;
using Clock = std::chrono::steady_clock;

template<class Work>
double median_seconds(Work work) {
    std::array<double, 7> samples{};
    work();
    work();
    for (double& seconds : samples) {
        const auto start = Clock::now();
        work();
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void report(std::string_view op, std::size_t bytes, double seconds, std::size_t m = 0) {
    std::cout << std::left << std::setw(12) << op << std::right;
    if (m) std::cout << "M=" << std::setw(2) << m;
    else std::cout << "    ";
    std::cout << std::fixed << std::setprecision(2) << std::setw(10) << seconds * 1e3
              << " ms" << std::setw(10) << static_cast<double>(bytes) / seconds / 1e9
              << " GB/s\n";
}

double benchmark(std::size_t n, std::size_t k, Backend backend) {
    std::cout << "\n" << n << " x " << k << " (rows x columns)\n";
    std::mt19937 rng(42);
    auto sample = [&] {
        return static_cast<float>(static_cast<int>(rng() & 65535u) - 32768) / 32768.f;
    };
    std::vector<float> weights(n * k);
    std::generate(weights.begin(), weights.end(), sample);
    std::vector<BlockNVFP4> blocks(n * k / block_size);
    const auto packed_bytes = blocks.size() * sizeof(BlockNVFP4);
    const auto conversion_bytes = packed_bytes + weights.size() * sizeof(float);
    float global = 0.f;
    const double quant = median_seconds([&] {
        global = quantize_fp32_to_nvfp4(weights, blocks, backend);
    });
    report("quantize", conversion_bytes, quant);

    const double dequant = median_seconds([&] {
        dequantize_nvfp4_to_fp32(blocks, global, weights, backend);
    });
    report("dequantize", conversion_bytes, dequant);
    double checksum = global;
    for (float v : weights) checksum += v;

    const MatrixViewNVFP4 matrix{blocks, n, k, global};
    for (std::size_t m : {1u, 4u, 8u, 16u}) {
        std::vector<float> x(m * k), y(m * n);
        std::generate(x.begin(), x.end(), sample);
        const double seconds = median_seconds([&] {
            gemv_nvfp4_fp32(matrix, x, y, m, backend);
        });
        report("gemv", packed_bytes, seconds, m);
        for (float v : y) checksum += v;
    }
    return checksum;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::cerr << "usage: bench_nvfp4 [--scalar]\n";
        return 2;
    }
    const auto backend = argc == 2 ? Backend::Scalar : resolve_backend();
    std::cout << "Backend " << (backend == Backend::AVX2 ? "AVX2+FMA" : "Scalar")
              << ", one thread, median of 7 after 2 warmups\n"
              << "Conversions count FP32 + packed bytes. GEMV counts packed weights once.\n";
    double checksum = benchmark(4096, 4096, backend);
    checksum += benchmark(5120, 2304, backend);
    std::cout << "\nChecksum " << checksum << '\n';
    return std::isfinite(checksum) ? 0 : 1;
}
