// SPDX-License-Identifier: MIT
#include "mxfp4.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {

using namespace mxfp4;

template<class Fn>
void measure(std::string_view op, std::size_t m, std::size_t bytes, Fn fn) {
    using clock = std::chrono::steady_clock;
    for (int i = 0; i < 2; ++i) fn();
    std::array<double, 9> samples{};
    for (double& ms : samples) {
        const auto start = clock::now();
        fn();
        ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    const double ms = samples[samples.size() / 2];
    const double gbps = static_cast<double>(bytes) / (ms * 1.e6);
    std::cout << std::left << std::setw(10) << op << std::right << std::setw(3);
    if (m) std::cout << m;
    else std::cout << '-';
    std::cout << std::fixed << std::setprecision(3) << std::setw(12) << ms
              << std::setw(12) << gbps << '\n';
}

void run(std::size_t rows, std::size_t cols, Backend backend) {
    std::vector<float> weights(rows * cols), inputs(16 * cols), outputs(16 * rows);
    std::vector<BlockMXFP4> packed(weights.size() / block_size);
    std::mt19937 gen(42);
    auto value = [&] { return static_cast<float>(gen() >> 8) * 0x1p-23f - 1.f; };
    std::generate(weights.begin(), weights.end(), value);
    std::generate(inputs.begin(), inputs.end(), value);

    const std::size_t w_bytes = packed.size() * sizeof(BlockMXFP4);
    const std::size_t conversion_bytes = w_bytes + weights.size() * sizeof(float);
    std::cout << "\n" << rows << 'x' << cols << "\nOperation   M          ms        GB/s\n";
    measure("pack", 0, conversion_bytes, [&] {
        quantize_fp32_to_mxfp4(weights, packed, backend);
    });
    measure("dequant", 0, conversion_bytes, [&] {
        dequantize_mxfp4_to_fp32(packed, weights, backend);
    });
    double checksum = std::accumulate(weights.begin(), weights.end(), 0.);
    for (std::size_t m : {1u, 4u, 8u, 16u}) {
        const auto x = std::span(inputs).first(m * cols);
        auto y = std::span(outputs).first(m * rows);
        measure("gemv", m, w_bytes + x.size_bytes() + y.size_bytes(), [&] {
            gemv_mxfp4_fp32({packed, rows, cols}, x, y, m, backend);
        });
        checksum += std::accumulate(y.begin(), y.end(), 0.);
    }
    std::cout << "Checksum " << std::setprecision(7) << checksum << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    using namespace mxfp4;
    const std::string_view arg = argc == 2 ? argv[1] : "auto";
    Backend backend = Backend::Auto;
    if (arg == "scalar") backend = Backend::Scalar;
    else if (arg == "avx2") backend = Backend::AVX2;
    else if (argc > 2 || arg != "auto") {
        std::cerr << "Usage: bench_mxfp4 [auto|scalar|avx2]\n";
        return 1;
    }
    if (!backend_available(backend)) {
        std::cerr << "AVX2/FMA unavailable\n";
        return 1;
    }
    const auto selected = backend == Backend::Auto ? best_backend() : backend;
    std::cout << (selected == Backend::AVX2 ? "AVX2+FMA" : "Scalar")
              << ", median of 9 calls after 2 warmups, logical GB/s\n";
    run(4096, 4096, backend);
    run(5120, 2304, backend);
}
