// SPDX-License-Identifier: MIT
#include "avx_q4k_moe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace avx_q4k_moe;
using Clock = std::chrono::steady_clock;

const char* name(Backend b) {
    switch (b) {
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVX_VNNI: return "AVX-VNNI";
    default: return "Auto";
    }
}

template<class Function>
double median_ms(Function call) {
    const auto start = Clock::now();
    call(); // warm up and estimate how many calls to time per sample
    const double first = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    const int repeats = static_cast<int>(std::clamp(10.0 / std::max(0.001, first), 1.0, 100.0));
    std::array<double, 7> samples{};
    for (auto& sample : samples) {
        const auto begin = Clock::now();
        for (int n = 0; n < repeats; ++n) call();
        sample = std::chrono::duration<double, std::milli>(Clock::now() - begin).count() / repeats;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void measure(std::size_t h, std::size_t i) {
    std::mt19937 rng(42);
    auto sample = [&]() { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f; };
    const auto count = h * i / QK_K;
    std::vector<BlockQ4K> weights(3 * count);
    const float gate_scale = 1.0f / std::sqrt(static_cast<float>(h));
    const float down_scale = 1.0f / std::sqrt(static_cast<float>(i));
    for (std::size_t k = 0; k < weights.size(); ++k) {
        const float scale = k < 2 * count ? gate_scale : down_scale;
        float block[QK_K];
        for (float& x : block) x = scale * sample();
        weights[k] = quantize_q4k(block);
    }
    const ExpertView expert{h, i, {weights.data(), count, h / QK_K},
                            {weights.data() + count, count, h / QK_K},
                            {weights.data() + 2 * count, count, i / QK_K}};
    const auto bytes = weights.size() * sizeof(BlockQ4K);
    std::vector<float> x(max_tokens * h), y(x.size()), baseline(x.size());
    for (float& v : x) v = sample();
    std::vector<std::byte> scratch(scratch_bytes(h, i, max_tokens));

    for (std::size_t m : {1, 4, 5, 8}) {
        double scalar_ms = 0;
        for (auto backend : {Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI}) {
            if (!available(backend)) continue;
            const auto elapsed = median_ms([&]() {
                if (forward(expert, m, x, y, scratch, backend) != Status::Ok) {
                    std::fputs("Forward failed\n", stderr);
                    std::exit(EXIT_FAILURE);
                }
            });
            if (backend == Backend::Scalar) {
                scalar_ms = elapsed;
                baseline = y;
            }
            for (std::size_t j = 0; j < m * h; ++j) {
                if (!std::isfinite(y[j]) || std::abs(y[j] - baseline[j]) > 1e-6f) {
                    std::fputs("Backend mismatch\n", stderr);
                    std::exit(EXIT_FAILURE);
                }
            }
            std::printf("%5zu %5zu %2zu  %-8s %11.4f %9.2f %8.2fx\n",
                        h, i, m, name(backend), elapsed, bytes / (elapsed * 1e6), scalar_ms / elapsed);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main() {
    std::printf("Best backend %s, one thread, median of 7 warm samples\n", name(best_backend()));
    std::puts("    H     I  M  Backend    ms/expert      GB/s   Speedup");
    measure(2048, 1024);
    measure(5120, 2304);
}
