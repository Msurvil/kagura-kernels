// SPDX-License-Identifier: MIT
#include <iq3s/iq3s.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace iq3s;
using Clock = std::chrono::steady_clock;

struct Weights {
    std::vector<BlockIQ3S> data;
    MatrixView view;

    Weights(std::size_t rows, std::size_t cols, std::mt19937& rng)
        : data(rows * (cols / QK_K)),
          view{std::as_bytes(std::span(data)), rows, cols, (cols / QK_K) * sizeof(BlockIQ3S)} {
        // All bit patterns for indices, signs and sub-scales are valid.
        for (auto& block : data) {
            auto bytes = std::as_writable_bytes(std::span(&block, 1));
            for (auto& value : bytes) value = static_cast<std::byte>(rng() & 255);
            block.d = static_cast<std::uint16_t>(0x0600 + rng() % 1024);
        }
    }
};

template<class Call>
double median_ms(Call call) {
    auto measure = [&](int count) {
        const auto start = Clock::now();
        for (int k = 0; k < count; ++k) call();
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / count;
    };
    const int repeats = static_cast<int>(std::clamp(15.0 / measure(1), 1.0, 100.0));
    std::array<double, 7> samples{};
    for (auto& sample : samples) sample = measure(repeats);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void bench(std::size_t h, std::size_t i) {
    std::mt19937 rng(1942);
    Weights gate(i, h, rng), up(i, h, rng), down(h, i, rng);
    const ExpertView expert{gate.view, up.view, down.view};
    const auto bytes = static_cast<double>(3 * h * i / QK_K * sizeof(BlockIQ3S));
    for (std::size_t m : {1u, 4u, 5u, 8u}) {
        std::vector<float> x(m * h), y(m * h), reference;
        std::generate(x.begin(), x.end(), [&] { return std::uniform_real_distribution<float>(-1, 1)(rng); });
        std::vector<std::byte> scratch(scratch_bytes(expert, m));
        double baseline = 0;
        for (auto backend : {Backend::Scalar, Backend::AVX2, Backend::AVXVNNI}) {
            if (!available(backend)) continue;
            auto call = [&] {
                if (forward(expert, x, m, y, scratch, backend) != Status::Ok) std::abort();
            };
            const double ms = median_ms(call);
            if (backend == Backend::Scalar) {
                baseline = ms;
                reference = y;
            }
            for (std::size_t j = 0; j < y.size(); ++j) {
                if (!(std::abs(y[j] - reference[j]) <= 1e-5f * (1.0f + std::abs(reference[j])))) {
                    std::fprintf(stderr, "Parity failure at output %zu\n", j);
                    std::exit(1);
                }
            }
            std::printf("%5zu %5zu %2zu  %-9s %10.3f %9.3f %7.2fx\n",
                        h, i, m, backend_name(backend), ms, bytes / (ms * 1e6), baseline / ms);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main() {
    std::printf("Auto = %s, single thread, median of 7 samples\n", iq3s::backend_name(iq3s::best_backend()));
    std::puts("    H     I  M  Backend    ms/expert      GB/s  Speedup");
    bench(2048, 1024);
    bench(5120, 2304);
}
