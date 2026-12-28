// SPDX-License-Identifier: MIT
#include "avx_q80_gemv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace q80;
using Clock = std::chrono::steady_clock;

void run(std::size_t rows, std::size_t cols) {
    const auto stride = cols / QK8_0;
    std::vector<BlockQ8_0> w(rows * stride), x(16 * stride);
    std::vector<float> scratch(cols), y(16 * rows);
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> sample(-2.0f, 2.0f);
    for (auto* data : {&w, &x}) {
        for (std::size_t i = 0; i < data->size(); i += stride) {
            for (auto& v : scratch) v = sample(rng);
            if (!quantize_q8_0(scratch.data(), cols, data->data() + i)) std::abort();
        }
    }

    for (std::size_t m : {1u, 4u, 8u, 16u}) {
        const MatrixViewQ8_0 weights{w.data(), rows, cols, stride};
        const MatrixViewQ8_0 inputs{x.data(), m, cols, stride};
        auto measure = [&](int repeats) {
            const auto start = Clock::now();
            for (int i = 0; i < repeats; ++i)
                if (!gemm_q8_0_f32(weights, inputs, y.data(), rows)) std::abort();
            return std::chrono::duration<double>(Clock::now() - start).count() / repeats;
        };
        measure(1);
        const int repeats = static_cast<int>(std::clamp(0.025 / measure(1), 1.0, 100.0));
        std::array<double, 9> samples{};
        for (auto& t : samples) t = measure(repeats);
        std::sort(samples.begin(), samples.end());
        const double seconds = samples[samples.size() / 2];
        const double bytes = static_cast<double>(w.size() * sizeof(BlockQ8_0));
        const double ops = 2.0 * static_cast<double>(rows * cols * m);
        double checksum = 0;
        for (std::size_t i = 0; i < rows * m; ++i) checksum += y[i];
        std::printf("%5zu x %-5zu %3zu %10.3f %9.2f %10.2f %13.3f\n",
                    rows, cols, m, seconds * 1e3, bytes / seconds / 1e9, ops / seconds / 1e9, checksum);
    }
}
}  // namespace

int main() {
    std::printf("%s | single thread | median of 9 samples | GB/s counts weights once\n",
                q80::name(q80::resolve()));
    std::puts("    rows x K    M         ms      GB/s    GFLOP/s      checksum");
    run(4096, 4096);
    run(5120, 2304);
}
