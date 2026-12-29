// SPDX-License-Identifier: MIT
#include <simd_norm/norm.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace {
using namespace simd_norm;
using std::size_t;

constexpr size_t channels = 128, length = 32, groups = 8;
constexpr size_t width = channels * length;

template<class Function>
double measure(Function kernel) {
    using Clock = std::chrono::steady_clock;
    auto batch = [&](size_t iterations) {
        const auto start = Clock::now();
        for (size_t i = 0; i < iterations; ++i) {
            if (kernel(i) != Status::Ok) {
                std::fprintf(stderr, "Kernel failed or requested backend is unavailable.\n");
                std::exit(EXIT_FAILURE);
            }
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    // Warm up and calibrate. Even iteration counts restore the residual.
    size_t iterations = 2;
    while (batch(iterations) < 3000.) iterations *= 2;
    std::array<double, 7> times{};
    for (double& time : times) time = batch(iterations) / static_cast<double>(iterations);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

template<Element T>
void benchmark(const char* dtype, size_t m, Backend backend) {
    const size_t count = m * width;
    std::vector<T> x(count), minus_x(count), residual(count), y(count);
    std::vector<float> weight(width), bias(width);
    for (size_t i = 0; i < count; ++i) {
        // Dyadic inputs keep the alternating additions exact for all storage types.
        const float v = static_cast<float>(static_cast<int>((i * 37) % 127) - 63) / 64.f;
        x[i] = static_cast<T>(v);
        minus_x[i] = static_cast<T>(-v);
        residual[i] = static_cast<T>(static_cast<float>(i % 31) / 32.f);
    }
    for (size_t i = 0; i < width; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 19) / 19.f;
        bias[i] = static_cast<float>(i % 11) / 22.f;
    }
    const Options opt{weight.data(), bias.data(), 1e-5f, backend};
    const auto selected = backend == Backend::Auto ? best_backend<T>() : backend;
    auto report = [&](const char* name, size_t transfers, double us) {
        if (!std::isfinite(static_cast<float>(y[count / 2]))) std::exit(EXIT_FAILURE);
        const double bytes = static_cast<double>(transfers * count * sizeof(T));
        std::printf("%-6s %-6s %3zu  %-22s %10.3f %9.2f\n",
                    selected == Backend::AVX2 ? "AVX2" : "Scalar", dtype, m, name,
                    us, bytes / (us * 1000.));
    };
    report("LayerNorm", 2, measure([&](size_t) {
        return layernorm(x.data(), y.data(), m, width, opt);
    }));
    report("Residual+LayerNorm", 4, measure([&](size_t i) {
        return residual_add_layernorm(i % 2 ? minus_x.data() : x.data(), residual.data(),
                                      y.data(), m, width, opt);
    }));
    for (auto layout : {Layout::NCL, Layout::NLC}) {
        for (bool silu : {false, true}) {
            const char* name = layout == Layout::NCL
                ? (silu ? "GroupNorm NCL+SiLU" : "GroupNorm NCL")
                : (silu ? "GroupNorm NLC+SiLU" : "GroupNorm NLC");
            report(name, 2, measure([&](size_t) {
                return groupnorm(x.data(), y.data(), m, channels, length, groups, layout, silu, opt);
            }));
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    using namespace simd_norm;
    Backend backend = Backend::Auto;
    if (argc == 2 && std::string_view(argv[1]) == "--scalar") backend = Backend::Scalar;
    else if (argc == 2 && std::string_view(argv[1]) == "--avx2") backend = Backend::AVX2;
    else if (argc != 1) {
        std::fprintf(stderr, "Usage: bench_norm [--scalar|--avx2]\n");
        return EXIT_FAILURE;
    }
    std::printf("D=%zu, N=M, C=%zu, L=%zu, G=%zu; median of 7 batches, logical GB/s\n",
                width, channels, length, groups);
    std::puts("ISA    Type     M  Kernel                         us      GB/s");
    for (std::size_t m : {1u, 8u, 64u}) {
        benchmark<float>("FP32", m, backend);
        benchmark<fp16>("FP16", m, backend);
        benchmark<bf16>("BF16", m, backend);
    }
}
