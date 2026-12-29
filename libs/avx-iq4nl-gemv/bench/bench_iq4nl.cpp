// SPDX-License-Identifier: MIT
#include <iq4nl/iq4nl.hpp>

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
using namespace iq4nl;
using Clock = std::chrono::steady_clock;

const char* name(Backend backend) {
    switch (backend) {
    case Backend::AVX2: return "avx2";
    case Backend::AVX_VNNI: return "avx-vnni";
    case Backend::Scalar: return "scalar";
    default: return "auto";
    }
}

void require(bool success) {
    if (!success) {
        std::fputs("Benchmark validation failed\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

void benchmark(std::size_t rows, std::size_t cols, Backend backend) {
    const std::size_t stride = cols / QK;
    std::mt19937 random(2026);
    std::normal_distribution<float> gaussian;
    std::vector<BlockIQ4NL> weights(rows * stride);
    std::vector<BlockQ8_0> x(16 * stride);
    std::vector<float> src(16 * cols), y(16 * rows);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t i = 0; i < cols; ++i) src[i] = gaussian(random);
        require(quantize_iq4nl(std::span(src).first(cols),
                               std::span(weights).subspan(row * stride, stride)));
    }
    for (float& f : src) f = gaussian(random);
    require(quantize_q8_0(src, x));
    const MatrixViewIQ4NL w{weights, rows, cols};
    const double bytes = static_cast<double>(w.blocks.size_bytes());

    for (std::size_t m : {1u, 4u, 8u, 16u}) {
        auto measure = [&](int repetitions) {
            const auto start = Clock::now();
            for (int i = 0; i < repetitions; ++i) {
                require(gemm(w, x, m, y, backend));
            }
            const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
            return elapsed.count() / repetitions;
        };
        // Warm up, then amortize clock overhead over roughly 15 ms per sample.
        const double warmup = measure(2);
        const int repetitions = static_cast<int>(std::clamp(15.0 / warmup, 1.0, 100.0));
        std::array<double, 9> samples;
        for (auto& sample : samples) sample = measure(repetitions);
        std::sort(samples.begin(), samples.end());
        const double ms = samples[samples.size() / 2];
        double checksum = 0;
        for (std::size_t i = 0; i < m * rows; ++i) checksum += y[i];
        require(std::isfinite(checksum) && ms > 0);
        std::printf("%5zu x %-5zu %3zu %10.3f %10.3f %14.3f\n",
                    rows, cols, m, ms, bytes / (ms * 1e6), checksum);
        std::fflush(stdout);
    }
}
} // namespace

int main(int argc, char** argv) {
    Backend backend = Backend::Auto;
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        for (auto b : {Backend::AVX2, Backend::AVX_VNNI, Backend::Scalar}) {
            if (arg == name(b)) backend = b;
        }
        if (argc != 2 || arg != name(backend)) {
            std::fputs("Usage: bench_iq4nl [auto|scalar|avx2|avx-vnni]\n", stderr);
            return EXIT_FAILURE;
        }
    }
    if (!available(backend)) {
        std::fprintf(stderr, "Backend %s unavailable\n", name(backend));
        return EXIT_FAILURE;
    }
    std::printf("Backend %s, median of 9 samples, packed weight GB/s per batch\n",
                name(backend == Backend::Auto ? best_backend() : backend));
    std::puts(" rows x cols    M         ms       GB/s       checksum");
    benchmark(4096, 4096, backend);
    benchmark(5120, 2304, backend);
}
