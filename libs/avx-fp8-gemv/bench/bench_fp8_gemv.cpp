// SPDX-License-Identifier: MIT
#include "avx_fp8_gemv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace avx_fp8;

void measure(std::size_t rows, std::size_t cols, Backend backend) {
    std::mt19937 rng(42);
    std::vector<std::uint8_t> weights(rows * cols);
    for (auto& code : weights) {
        code = static_cast<std::uint8_t>(rng());
        if ((code & 127) == 127) --code;
    }
    std::vector<float> input(16 * cols), output(16 * rows);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& value : input) value = dist(rng);

    for (const unsigned block : {0u, 64u, 128u}) {
        const auto br = block ? block : 1;
        const auto bc = block ? block : cols;
        std::vector<float> scales(((rows + br - 1) / br) * ((cols + bc - 1) / bc));
        for (auto& value : scales) value = (2.0f + dist(rng)) / 448.0f;
        const MatrixViewFP8 w{rows, cols, br, bc, weights, scales};
        const auto multiply = block ? gemv_fp8_block_scaled : gemv_fp8_per_channel;
        for (const unsigned m : {1u, 4u, 8u, 16u}) {
            const auto run = [&] {
                if (!multiply(w, input, output, m, backend)) std::abort();
            };
            run();
            run();
            std::array<double, 9> seconds{};
            double check = 0;
            for (double& t : seconds) {
                const auto start = std::chrono::steady_clock::now();
                run();
                t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                check += output[m * rows - 1];
            }
            if (!std::isfinite(check)) std::abort();
            std::sort(seconds.begin(), seconds.end());
            const auto t = seconds[seconds.size() / 2];
            const auto bytes = weights.size() + sizeof(float) * (scales.size() + m * (rows + cols));
            const auto ops = 2.0 * m * static_cast<double>(weights.size());
            std::printf("%4zux%-4zu  %-7s %2u  %8.3f  %6.2f  %8.2f\n",
                        rows, cols, !block ? "channel" : block == 64 ? "64x64" : "128x128",
                        m, 1e3 * t, static_cast<double>(bytes) / (t * 1e9), ops / (t * 1e9));
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    using namespace avx_fp8;
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::fprintf(stderr, "Usage: bench_fp8_gemv [--scalar]\n");
        return 1;
    }
    const auto backend = argc == 2 ? Backend::Scalar : Backend::Auto;
    const bool simd = backend == Backend::Auto && backend_available(Backend::AVX2);
    std::printf("%s, one thread, median of 9 calls after 2 warmups\n",
                simd ? "AVX2 + FMA" : "Scalar");
    std::puts("weights    scales   M        ms    GB/s   GFLOP/s");
    measure(4096, 4096, backend);
    measure(5120, 2304, backend);
}
