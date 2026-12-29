// SPDX-License-Identifier: MIT
#include <q5k/q5k.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace q5k;

void require(bool ok) {
    if (!ok) {
        std::fputs("Benchmark validation failed\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

float sample(std::mt19937& rng) {
    return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
}

struct Weights {
    std::vector<BlockQ5K> data;
    MatrixView view;

    Weights(std::size_t rows, std::size_t cols, std::mt19937& rng)
        : data(rows * (cols / QK_K)),
          view{std::as_bytes(std::span(data)), rows, cols, cols / QK_K * sizeof(BlockQ5K)} {
        const float gain = std::sqrt(3.0f / static_cast<float>(cols));
        std::array<float, QK_K> values{};
        for (auto& block : data) {
            for (float& x : values) x = gain * sample(rng);
            require(quantize_q5k(values, {&block, 1}));
        }
    }
};

template<class Fn>
double time_expert(Fn run) {
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [&](int repeats) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) require(run());
        const auto elapsed = Clock::now() - start;
        return std::chrono::duration<double, std::milli>(elapsed).count() / repeats;
    };
    require(run());
    const auto warm_ms = elapsed_ms(1);
    const auto repeats = static_cast<int>(std::clamp(std::ceil(10.0 / warm_ms), 1.0, 100.0));
    std::array<double, 7> trials{};
    for (double& t : trials) t = elapsed_ms(repeats);
    std::sort(trials.begin(), trials.end());
    return trials[trials.size() / 2];
}

void measure(std::size_t h, std::size_t i) {
    std::mt19937 rng(123);
    const Weights gate(i, h, rng), up(i, h, rng), down(h, i, rng);
    const ExpertView expert{gate.view, up.view, down.view};
    const double bytes = static_cast<double>(3 * i * h / QK_K * sizeof(BlockQ5K));
    for (std::size_t m : {1u, 4u, 5u, 8u}) {
        std::vector<float> input(m * h), output(m * h), reference;
        std::vector<std::byte> scratch(scratch_bytes(expert, m));
        for (float& x : input) x = sample(rng);
        double baseline = 0;
        for (auto backend : {Backend::Scalar, Backend::AVX2, Backend::AVXVNNI}) {
            if (!available(backend)) continue;
            const double ms = time_expert([&] {
                return forward(expert, m, input, output, scratch, backend);
            });
            if (backend == Backend::Scalar) {
                baseline = ms;
                reference = output;
            }
            const auto checksum = std::accumulate(output.begin(), output.end(), 0.0);
            require(std::isfinite(checksum) && output == reference);
            const char* name = backend == Backend::Scalar ? "Scalar" :
                               backend == Backend::AVX2 ? "AVX2" : "AVX-VNNI";
            std::printf("%5zu %5zu %2zu  %-8s %10.3f %9.2f %8.2fx %11.5f\n",
                        h, i, m, name, ms, bytes / (ms * 1e6), baseline / ms, checksum);
            std::fflush(stdout);
        }
    }
}
}  // namespace

int main() {
    if (!q5k::available(q5k::Backend::AVX2)) std::puts("AVX2 unavailable");
    if (!q5k::available(q5k::Backend::AVXVNNI)) std::puts("AVX-VNNI unavailable");
    std::puts("    H     I  M  backend   ms/expert      GB/s   speedup    checksum");
    measure(2048, 1024);
    measure(5120, 2304);
}
