// SPDX-License-Identifier: MIT
#include "fixtures.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace iq2xxs;
using Clock = std::chrono::steady_clock;

const char* name(Backend backend) {
    switch (backend) {
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVX_VNNI: return "AVX-VNNI";
    default: return "Auto";
    }
}

double measure(ExpertView expert, std::span<const float> x, std::span<float> y,
               std::span<std::byte> scratch, std::size_t m, Backend backend) {
    const auto sample = [&](unsigned count) {
        const auto start = Clock::now();
        for (unsigned j = 0; j < count; ++j) {
            if (!forward(expert, x, y, scratch, m, backend)) std::abort();
        }
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / count;
    };
    const double warmup = sample(1);
    const auto count = static_cast<unsigned>(std::clamp(20.0 / warmup, 1.0, 128.0));
    std::array<double, 5> times{};
    for (double& time : times) time = sample(count);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void benchmark(std::size_t h, std::size_t i) {
    std::mt19937 rng(2026);
    const fixtures::Matrix gate(i, h, rng), up(i, h, rng), down(h, i, rng);
    const ExpertView expert{gate.view(), up.view(), down.view()};
    const double bytes = static_cast<double>(3 * h * i / QK * sizeof(BlockIQ2XXS));
    for (const std::size_t m : {1u, 4u, 5u, 8u}) {
        const auto x = fixtures::activations(m * h, rng);
        std::vector<float> y(m * h), reference;
        std::vector<std::byte> scratch(expert.scratch_bytes(m));
        double baseline = 0;
        for (const auto backend : {Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI}) {
            if (!backend_available(backend)) continue;
            const double ms = measure(expert, x, y, scratch, m, backend);
            if (backend == Backend::Scalar) {
                baseline = ms;
                reference = y;
            }
            if (reference != y || !std::isfinite(y.front())) {
                std::fputs("Benchmark output mismatch\n", stderr);
                std::exit(1);
            }
            std::printf("| %zu | %zu | %zu | %s | %.3f | %.3f | %.2fx |\n",
                        h, i, m, name(backend), ms, bytes / (ms * 1e6), baseline / ms);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main() {
    std::puts("| H | I | M | Backend | ms/expert | GB/s | Speedup |");
    std::puts("|--:|--:|--:|:--------|----------:|-----:|--------:|");
    benchmark(2048, 1024);
    benchmark(5120, 2304);
}
