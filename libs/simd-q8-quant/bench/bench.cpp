// SPDX-License-Identifier: MIT
#include "simd_q8/quant.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
using namespace simd_q8;

constexpr std::size_t capacity = 14336 * 8;
alignas(64) float gate[capacity], up[capacity], temp[capacity];
alignas(64) BlockQ8_1 fused[block_count(capacity)], unfused[block_count(capacity)];

using Clock = std::chrono::steady_clock;
constexpr std::size_t samples = 11;

template<class F>
double time_us(F run, int iterations) {
    const auto begin = Clock::now();
    for (int i = 0; i < iterations; ++i) {
        run();
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - begin);
    return elapsed.count() / iterations;
}

double median(std::array<double, samples> times) {
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

bool measure(int n, int m) {
    const auto count = static_cast<std::size_t>(n * m);
    const auto bytes = block_count(count) * sizeof(BlockQ8_1);
    const auto two_pass = [count] {
        swiglu_fp32(gate, up, temp, count);
        quantize_fp32_to_q8_1(temp, unfused, count);
    };
    const auto one_pass = [count] { fused_swiglu_fp32_to_q8_1(gate, up, fused, count); };

    two_pass();
    one_pass();
    if (std::memcmp(fused, unfused, bytes) != 0) {
        std::fprintf(stderr, "Mismatched blocks for N=%d M=%d\n", n, m);
        return false;
    }
    // Calibrate to at least 2 ms per sample and alternate timing order.
    int repeats = 1;
    while (repeats < (1 << 20) && time_us(one_pass, repeats) * repeats < 2000) repeats *= 2;
    std::array<double, samples> a{}, b{};
    for (std::size_t i = 0; i < samples; ++i) {
        if (i % 2 == 0) a[i] = time_us(two_pass, repeats);
        b[i] = time_us(one_pass, repeats);
        if (i % 2 != 0) a[i] = time_us(two_pass, repeats);
    }
    const double u = median(a), f = median(b);
    const double kb = static_cast<double>(2 * count * sizeof(float) + bytes) / 1000.0;
    std::printf("%5d  %d  %10.3f  %10.2f  %10.3f  %10.2f  %6.2fx\n",
                n, m, u, kb / u, f, kb / f, u / f);
    return std::memcmp(fused, unfused, bytes) == 0;
}
}  // namespace

int main() {
    std::mt19937 generator(42);
    std::normal_distribution<float> normal;
    for (std::size_t i = 0; i < capacity; ++i) {
        gate[i] = normal(generator);
        up[i] = normal(generator);
    }
    const auto backend = resolve_backend();
    std::printf("Backend %s, median of %zu, effective GB/s counts inputs and final output\n",
                backend == Backend::AVX_VNNI ? "AVX-VNNI" :
                backend == Backend::AVX2 ? "AVX2" : "Scalar", samples);
    std::puts("    N  M  unfused us        GB/s    fused us        GB/s  speedup");
    for (int n : {1024, 2304, 8192, 14336})
        for (int m : {1, 4, 8})
            if (!measure(n, m)) return 1;
    return 0;
}
