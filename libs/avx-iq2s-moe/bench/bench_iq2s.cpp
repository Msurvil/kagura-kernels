// SPDX-License-Identifier: MIT
#include <avx_iq2s_moe/iq2s.hpp>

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
using namespace iq2s;
using Clock = std::chrono::steady_clock;
using Blocks = std::vector<BlockIQ2S>;

Blocks make_weights(std::size_t rows, std::size_t cols, std::mt19937& rng) {
    Blocks data(rows * (cols / QK_K));
    const float scale = 0.02f / std::sqrt(static_cast<float>(cols));
    for (auto& block : data) {
        block.d = fp32_to_fp16(scale * (0.75f + 0.0005f * static_cast<float>(rng() % 1000)));
        for (auto& v : block.qs) v = static_cast<std::uint8_t>(rng());
        for (auto& v : block.qh) v = static_cast<std::uint8_t>(rng());
        for (auto& v : block.scales) v = static_cast<std::uint8_t>(rng());
    }
    return data;
}

template<class Fn>
double measure(Fn run) {
    const auto start = Clock::now();
    run(); // warm the data and estimate repetitions
    using Millis = std::chrono::duration<double, std::milli>;
    const double warmup = Millis(Clock::now() - start).count();
    const int repeat = static_cast<int>(std::clamp(15.0 / warmup, 1.0, 256.0));
    std::array<double, 7> times{};
    for (double& t : times) {
        const auto t0 = Clock::now();
        for (int n = 0; n < repeat; ++n) run();
        t = Millis(Clock::now() - t0).count() / repeat;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void benchmark(std::size_t h, std::size_t i) {
    std::mt19937 rng(373);
    const auto gate = make_weights(i, h, rng);
    const auto up = make_weights(i, h, rng);
    const auto down = make_weights(h, i, rng);
    const ExpertView expert{{std::as_bytes(std::span(gate)), i, h},
                            {std::as_bytes(std::span(up)), i, h},
                            {std::as_bytes(std::span(down)), h, i}};
    const double bytes = static_cast<double>(gate.size() + up.size() + down.size()) * sizeof(BlockIQ2S);
    for (std::size_t m : {1U, 4U, 5U, 8U}) {
        std::vector<float> x(m * h), y(m * h), ref;
        for (auto& value : x) {
            value = static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 10000;
        }
        std::vector<std::byte> scratch(scratch_bytes(expert, m));
        double baseline = 0;
        for (auto be : {Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI}) {
            if (!available(be)) continue;
            const auto ms = measure([&] {
                if (!forward(expert, m, x, y, scratch, be)) {
                    std::fputs("forward failed\n", stderr);
                    std::exit(1);
                }
            });
            if (be == Backend::Scalar) {
                baseline = ms;
                ref = y;
            }
            if (y != ref) {
                std::fputs("backend mismatch\n", stderr);
                std::exit(1);
            }
            const char* label = be == Backend::Scalar ? "Scalar" :
                                be == Backend::AVX2 ? "AVX2" : "AVX-VNNI";
            std::printf("%5zu %5zu %2zu %9s %10.3f %8.3f %8.2fx %11.4f\n",
                        h, i, m, label, ms, bytes / (ms * 1e6), baseline / ms,
                        std::accumulate(y.begin(), y.end(), 0.0));
            std::fflush(stdout);
        }
    }
}

} // namespace

int main() {
    std::puts("Single thread, median of 7 samples, effective GB/s counts weights once per expert");
    if (!available(Backend::AVX2)) std::puts("AVX2 unavailable");
    if (!available(Backend::AVX_VNNI)) std::puts("AVX-VNNI unavailable");
    std::puts("    H     I  M   backend  ms/expert     GB/s    speedup    checksum");
    benchmark(2048, 1024);
    benchmark(5120, 2304);
}
