// SPDX-License-Identifier: MIT
#include "simd_rmsnorm_rope.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string_view>
#include <vector>

namespace {
using namespace simd_rmsnorm_rope;
using Clock = std::chrono::steady_clock;

void check(Status status) {
    if (status != Status::Ok) {
        std::fprintf(stderr, "kernel returned status %d\n", static_cast<int>(status));
        std::exit(1);
    }
}

template<class Operation>
void measure(const char* kernel, std::size_t bytes, Operation call) {
    auto time_batch = [&](std::size_t count) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) check(call(i));
        return std::chrono::duration<double>(Clock::now() - start).count();
    };

    // Even batch lengths restore the initial residual. Warm and calibrate
    // outside the seven measured batches.
    std::size_t count = 2;
    while (time_batch(count) < 0.003) count *= 2;
    std::array<double, 7> samples{};
    for (auto& elapsed : samples) elapsed = time_batch(count) / static_cast<double>(count);
    std::sort(samples.begin(), samples.end());
    const double seconds = samples[samples.size() / 2];
    std::printf("  %-18s %9.3f us %8.2f GB/s\n", kernel, 1e6 * seconds,
                static_cast<double>(bytes) / (seconds * 1e9));
}

template<Element T>
void benchmark(const char* name, Backend backend, std::size_t m) {
    constexpr std::size_t heads = 32, dim = 128, hidden = heads * dim;
    constexpr float eps = 1e-6f;
    const Shape shape{m, heads, dim};
    const auto count = m * hidden;
    std::vector<T> x(count), neg(count), residual(count), y(count), w(hidden);
    // Small dyadic values make each residual add and its inverse exact.
    for (std::size_t i = 0; i < count; ++i) {
        const float v = (static_cast<float>((i * 11) % 53) - 26) / 16;
        x[i] = T(v);
        neg[i] = T(-v);
        residual[i] = T(static_cast<float>(i % 17) / 16);
    }
    for (std::size_t i = 0; i < hidden; ++i) w[i] = T(0.75f + static_cast<float>(i % 16) / 32);
    std::vector<std::int32_t> positions(m);
    std::iota(positions.begin(), positions.end(), 1);
    std::vector<float> c((m + 1) * dim / 2), s(c.size());
    check(rope_precompute_tables(c.data(), s.data(), m + 1, dim));
    const RopeTables tables{c.data(), s.data(), m + 1, dim};

    const auto actual = backend == Backend::Auto ? best_backend<T>() : backend;
    std::printf("%s %s M=%zu\n", name, actual == Backend::AVX2 ? "AVX2" : "Scalar", m);
    const auto bytes = count * sizeof(T);
    measure("RMSNorm", 2 * bytes, [&](std::size_t) {
        return rmsnorm(x.data(), w.data(), y.data(), m, hidden, eps, backend);
    });
    measure("Residual+RMSNorm", 4 * bytes, [&](std::size_t i) {
        return rmsnorm_residual(i % 2 ? neg.data() : x.data(), residual.data(), w.data(),
                                y.data(), m, hidden, eps, backend);
    });
    for (auto layout : {Layout::NeoX, Layout::GPTJ}) {
        const bool neox = layout == Layout::NeoX;
        measure(neox ? "RoPE NeoX" : "RoPE GPT-J", 2 * bytes, [&](std::size_t) {
            return rope_apply(x.data(), y.data(), shape, positions.data(), tables, layout, backend);
        });
        measure(neox ? "QK-Norm+RoPE NeoX" : "QK-Norm+RoPE GPT-J", 2 * bytes, [&](std::size_t) {
            return rmsnorm_rope_fused(x.data(), w.data(), y.data(), shape, positions.data(),
                                      tables, layout, eps, backend);
        });
    }
    if (!std::isfinite(static_cast<float>(y.back()))) std::abort();
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::fprintf(stderr, "Usage: bench_rmsnorm_rope [--scalar]\n");
        return 2;
    }
    const auto backend = argc == 2 ? Backend::Scalar : Backend::Auto;
    std::puts("4096 features, 32 heads x 128, full rotary. Median of 7 warm batches.");
    std::puts("GB/s counts input and output bytes including residual reads and writes.");
    for (auto m : {1u, 8u, 64u}) {
        benchmark<float>("FP32", backend, m);
        benchmark<fp16>("FP16", backend, m);
        benchmark<bf16>("BF16", backend, m);
    }
}
