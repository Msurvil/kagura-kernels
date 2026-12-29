// SPDX-License-Identifier: MIT
#include <q3k/q3k.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace q3k;
using std::size_t;

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", what);
        std::exit(1);
    }
}

MatrixView matrix(std::span<const BlockQ3K> blocks, size_t rows, size_t cols) {
    return {std::as_bytes(blocks), rows, cols, cols / QK_K * sizeof(BlockQ3K)};
}

template<class Fn>
double measure(Fn run) {
    using Clock = std::chrono::steady_clock;
    auto time = [&](int repetitions) {
        const auto start = Clock::now();
        for (int j = 0; j < repetitions; ++j) run();
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count()
               / repetitions;
    };
    const double warmup = time(1);
    const int count = static_cast<int>(std::clamp(std::ceil(10.0 / warmup), 1.0, 64.0));
    std::array<double, 7> times;
    for (double& ms : times) ms = time(count);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void benchmark(size_t h, size_t i) {
    const size_t blocks = h * i / QK_K;
    std::vector<BlockQ3K> weights(3 * blocks);
    std::mt19937 rng(125);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    float row[QK_K];
    for (auto& w : weights) {
        for (auto& v : row) v = dist(rng) * 0.025f;
        require(quantize_q3k(row, {&w, 1}), "weight preparation failed");
    }
    const auto all = std::span(weights);
    const ExpertView e{matrix(all.first(blocks), i, h), matrix(all.subspan(blocks, blocks), i, h),
                       matrix(all.last(blocks), h, i)};
    const double bytes = static_cast<double>(all.size_bytes());
    for (size_t m : {1u, 4u, 5u, 8u}) {
        std::vector<float> x(m * h), output(m * h), ref(m * h);
        for (auto& v : x) v = dist(rng);
        std::vector<std::byte> scratch(scratch_bytes(e, m));
        double baseline = 0;
        for (Backend b : {Backend::Scalar, Backend::AVX2, Backend::AVXVNNI}) {
            if (!backend_available(b)) continue;
            const double ms = measure([&] {
                require(forward(e, m, x, output, scratch, b), "expert forward failed");
            });
            if (b == Backend::Scalar) {
                baseline = ms;
                ref = output;
            } else {
                require(output == ref, "backend output differs from scalar");
            }
            const char* name = b == Backend::Scalar ? "Scalar" :
                               b == Backend::AVX2 ? "AVX2" : "AVX-VNNI";
            std::printf("%5zu %5zu %2zu  %-9s %10.3f %9.2f %8.2fx\n",
                        h, i, m, name, ms, bytes / (ms * 1e6), baseline / ms);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main() {
    std::puts("Full expert, single thread, warm median, packed weights counted once");
    std::puts("    H     I  M  backend    ms/expert      GB/s  speedup");
    benchmark(2048, 1024);
    benchmark(5120, 2304);
}
