// SPDX-License-Identifier: MIT
#include "avx_q2k_moe/q2k.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace q2k;
using Clock = std::chrono::steady_clock;

struct Variant {
    Backend backend;
    const char* name;
};
constexpr Variant variants[] = {{Backend::Scalar, "Scalar"}, {Backend::AVX2, "AVX2"},
                                {Backend::AVXVNNI, "AVX-VNNI"}};

template<class F>
double median_ms(F run) {
    run();
    const auto measure = [&](int repetitions) {
        const auto begin = Clock::now();
        for (int i = 0; i < repetitions; ++i) run();
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };
    int repetitions = 1;
    while (repetitions < 1024 && measure(repetitions) < 5.0) repetitions *= 2;
    std::array<double, 9> samples;
    for (auto& sample : samples) sample = measure(repetitions) / repetitions;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark(std::size_t h, std::size_t i) {
    const std::size_t n = h * i / QK_K;
    std::vector<BlockQ2K> weights(3 * n);
    std::mt19937 rng(1341);
    // Directly populate normal-sized, finite Q2_K blocks outside the timed loop.
    for (auto& block : weights) {
        for (auto& code : block.qs) code = static_cast<std::uint8_t>(rng());
        for (auto& scale : block.scales) scale = static_cast<std::uint8_t>(rng());
        block.d = 0x1400;
        block.dmin = 0x1600;
    }
    const ExpertView expert{MatrixView::dense({weights.data(), n}, i, h),
                            MatrixView::dense({weights.data() + n, n}, i, h),
                            MatrixView::dense({weights.data() + 2 * n, n}, h, i)};
    const double bytes = static_cast<double>(weights.size() * sizeof(BlockQ2K));
    for (std::size_t m : {1u, 4u, 5u, 8u}) {
        std::vector<float> x(h * m), y(h * m), reference;
        for (auto& v : x) v = static_cast<float>(rng() % 2001) * 0.001f - 1.0f;
        std::vector<std::byte> scratch(scratch_bytes(expert, m));
        double baseline = 0;
        for (auto [backend, name] : variants) {
            if (!available(backend)) continue;
            const auto run = [&] {
                if (forward(expert, x, m, y, scratch, backend) != Status::ok) {
                    std::fprintf(stderr, "Forward failed on %s\n", name);
                    std::exit(EXIT_FAILURE);
                }
            };
            const auto ms = median_ms(run);
            if (backend == Backend::Scalar) {
                baseline = ms;
                reference = y;
            }
            for (std::size_t j = 0; j < y.size(); ++j) {
                if (!(std::abs(y[j] - reference[j]) <= 1e-5f * (1 + std::abs(reference[j])))) {
                    std::fprintf(stderr, "Output mismatch on %s at %zu\n", name, j);
                    std::exit(EXIT_FAILURE);
                }
            }
            std::printf("%5zu %5zu %2zu  %-9s %10.4f %9.3f %7.2fx\n",
                        h, i, m, name, ms, bytes / (ms * 1e6), baseline / ms);
        }
    }
}
}  // namespace

int main() {
    for (auto [backend, name] : variants)
        if (!q2k::available(backend)) std::printf("%s unavailable\n", name);
    std::puts("    H     I  M  backend    ms/expert      GB/s  speedup");
    benchmark(2048, 1024);
    benchmark(5120, 2304);
}
