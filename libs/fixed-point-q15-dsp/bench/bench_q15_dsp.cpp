// SPDX-License-Identifier: MIT
#include "q15_dsp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace q15_dsp;
using Clock = std::chrono::steady_clock;
constexpr std::size_t block_size = 4096;
volatile std::uint64_t sink;

template<class Run>
void measure(Backend backend, const char* kernel, std::size_t size,
             std::size_t samples_per_call, Run run) {
    auto trial = [&](std::size_t calls) {
        std::uint64_t checksum = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < calls; ++i) checksum += static_cast<std::uint64_t>(run(i));
        const auto elapsed = Clock::now() - start;
        sink = checksum;
        return std::chrono::duration<double, std::nano>(elapsed).count();
    };

    std::size_t calls = 1;
    while (trial(calls) < 20'000'000.0) calls *= 2; // Warm up and calibrate to at least 20 ms.
    std::array<double, 7> timings{};
    for (double& t : timings) t = trial(calls) / static_cast<double>(calls * samples_per_call);
    std::sort(timings.begin(), timings.end());
    const auto ns = timings[timings.size() / 2];
    std::cout << std::left << std::setw(9) << (backend == Backend::AVX2 ? "AVX2" : "Scalar")
              << std::setw(7) << kernel << std::right << std::setw(6) << size
              << std::setw(15) << 1.0 / ns << std::setw(14) << ns << '\n';
}
} // namespace

int main() {
    std::mt19937 rng(9834);
    std::array<q15_t, block_size + 63> input{};
    std::array<q15_t, block_size> other{}, output{};
    for (auto& sample : input) sample = static_cast<q15_t>(rng());
    for (auto& sample : other) sample = static_cast<q15_t>(rng());

    std::cout << "Median of 7 trials, FIR blocks of " << block_size << " samples\n"
              << "Backend  Kernel   Size    G samples/s     ns/sample\n"
              << std::fixed << std::setprecision(3);
    for (const auto backend : {Backend::Scalar, Backend::AVX2}) {
        if (resolve_backend(backend) != backend) continue;
        for (const std::size_t n : {32u, 128u}) {
            const std::vector<q15_t> taps(n, static_cast<q15_t>(32768 / n));
            FirState state(taps);
            measure(backend, "FIR", n, block_size, [&](std::size_t i) {
                fir_filter_q15(state, std::span(input).first(block_size), output, backend);
                return output[i % block_size];
            });
        }
        for (const std::size_t n : {32u, 128u, 4096u}) {
            measure(backend, "Dot", n, n, [&](std::size_t i) {
                return dot_q15_q15(std::span(input).subspan(i % 64, n), std::span(other).first(n), backend);
            });
        }
    }
}
