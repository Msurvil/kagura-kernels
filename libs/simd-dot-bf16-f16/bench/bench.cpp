// SPDX-License-Identifier: MIT
#include "simd_dot_bf16_f16.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using namespace simd_dot;
using std::size_t;
using std::vector;
using u16 = std::uint16_t;
using Clock = std::chrono::steady_clock;

double checksum = 0;

struct Samples {
    std::uint32_t state = 8731;
    float operator()() {
        state = 1664525u * state + 1013904223u;
        return static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    }
};

template<class Prepare, class Run>
void measure(std::string_view name, size_t n, size_t m, size_t repeats,
             size_t bytes, size_t flops, Prepare prepare, Run run) {
    std::array<double, 9> times{};
    prepare();
    checksum += run(); // Warm up the code and data.
    for (double& elapsed : times) {
        prepare();
        const auto start = Clock::now();
        const double result = run();
        const auto stop = Clock::now();
        checksum += result;
        elapsed = std::chrono::duration<double>(stop - start).count();
    }
    std::sort(times.begin(), times.end());
    const double ns = 1e9 * times[times.size() / 2] / static_cast<double>(repeats);
    std::cout << std::left << std::setw(20) << name << std::right << std::setw(9) << n
              << std::setw(4) << m << std::fixed << std::setprecision(2)
              << std::setw(14) << ns / 1000 << std::setw(12) << static_cast<double>(bytes) / ns
              << std::setw(12) << static_cast<double>(flops) / ns << '\n';
}

void dots(size_t n) {
    Samples samples;
    vector<float> a(n), x(n);
    vector<u16> w(n), b(n);
    for (float& v : a) v = samples();
    for (float& v : x) v = samples();
    const size_t repeats = (size_t{1} << 26) / n;
    for (const bool half : {false, true}) {
        const auto pack = half ? fp32_to_fp16 : fp32_to_bf16;
        pack(a.data(), w.data(), n, Backend::Auto);
        pack(x.data(), b.data(), n, Backend::Auto);
        const auto mixed = half ? dot_fp16_fp32 : dot_bf16_fp32;
        const auto same = half ? dot_fp16_fp16 : dot_bf16_bf16;
        measure(half ? "dot_fp16_fp32" : "dot_bf16_fp32", n, 1, repeats, 6 * n, 2 * n, [] {}, [&] {
            double result = 0;
            for (size_t i = 0; i < repeats; ++i)
                result += mixed(w.data(), x.data(), n, Backend::Auto);
            return result;
        });
        measure(half ? "dot_fp16_fp16" : "dot_bf16_bf16", n, 1, repeats, 4 * n, 2 * n, [] {}, [&] {
            double result = 0;
            for (size_t i = 0; i < repeats; ++i)
                result += same(w.data(), b.data(), n, Backend::Auto);
            return result;
        });
    }
}

void gemv() {
    constexpr size_t n = 4096, repeats = 3;
    Samples samples;
    vector<u16> w(n * n);
    vector<float> x(8 * n), y(8 * n);
    for (float& v : x) v = samples();
    for (const bool half : {false, true}) {
        const auto encode = half ? float_to_fp16 : float_to_bf16;
        const auto kernel = half ? gemv_fp16_fp32 : gemv_bf16_fp32;
        for (auto& v : w) v = encode(samples());
        for (const size_t m : {1u, 4u, 8u}) {
            measure(half ? "gemv_fp16_fp32" : "gemv_bf16_fp32", n, m, repeats,
                    2 * n * n + 8 * m * n, 2 * n * n * m, [] {}, [&] {
                double result = 0;
                for (size_t i = 0; i < repeats; ++i) {
                    if (!kernel(w.data(), x.data(), y.data(), n, n, m, Backend::Auto))
                        std::abort();
                    result += y[m * n - 1 - i];
                }
                return result;
            });
        }
    }
}

void logits(size_t n) {
    const size_t repeats = (size_t{1} << 22) / n;
    Samples samples;
    vector<float> source(n * repeats), work(source.size());
    for (float& v : source) v = samples() * 10;
    // Each input is normalized just once per sample. Restore outside the timer.
    measure("softmax_fp32", n, 1, repeats, 8 * n, 3 * n + 1, [&] { work = source; }, [&] {
        double result = 0;
        for (size_t i = 0; i < repeats; ++i) {
            auto* row = work.data() + i * n;
            softmax_fp32_inplace(row, n);
            result += row[0];
        }
        return result;
    });
    measure("logsumexp_fp32", n, 1, repeats, 4 * n, 2 * n + 1, [] {}, [&] {
        double result = 0;
        for (size_t i = 0; i < repeats; ++i)
            result += logsumexp_fp32(source.data() + i * n, n);
        return result;
    });
}

} // namespace

int main() {
    std::cout << "Backend " << (resolve_backend() == Backend::AVX2 ? "AVX2 + FMA + F16C" : "Scalar")
              << "   median of 9 samples, effective bandwidth\n"
              << "kernel                      N   M       us/call        GB/s     GFLOP/s\n";
    dots(4096);
    dots(1048576);
    gemv();
    for (const auto n : {1024u, 32768u, 131072u}) logits(n);
    std::cout << "Checksum " << checksum << '\n';
    return std::isfinite(checksum) ? EXIT_SUCCESS : EXIT_FAILURE;
}
