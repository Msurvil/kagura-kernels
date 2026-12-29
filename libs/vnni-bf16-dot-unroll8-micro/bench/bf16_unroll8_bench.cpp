#include "vnni/gemv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

using clock_type = std::chrono::steady_clock;

struct entry {
    vnni::kernel impl;
    const char* name;
};

constexpr std::array cases{
    entry{vnni::kernel::scalar_fp64, "scalar64"},
    entry{vnni::kernel::avx2_1acc, "avx2-1acc"},
    entry{vnni::kernel::unroll8, "unroll8-1row"},
    entry{vnni::kernel::unroll8_2row, "unroll8-2row"},
    entry{vnni::kernel::unroll8_4row, "unroll8-4row"}
};

template<class T>
void flush_lines(const std::vector<T>& data) {
#if defined(__x86_64__) || defined(_M_X64)
    for (std::size_t i = 0; i < data.size(); i += 64 / sizeof(T)) {
        _mm_clflush(data.data() + i);
    }
    _mm_clflush(&data.back()); // May occupy a partial cache line.
    _mm_mfence();
#else
    (void)data;
#endif
}

void require(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "Invalid benchmark dimensions or buffers.\n");
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
void run(vnni::shape d, bool cold) {
    std::vector<vnni::bf16> weights(d.rows * d.k);
    std::vector<T> x(d.tokens * d.k);
    std::vector<float> y(d.tokens * d.rows);
    std::vector<double> gold(y.size());
    std::uint32_t state = 0x95024a13u;
    auto sample = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    };
    for (auto& w : weights) {
        w = vnni::bf16::from_float(sample());
    }
    for (auto& a : x) {
        if constexpr (std::is_same_v<T, float>) {
            a = sample();
        } else {
            a = vnni::bf16::from_float(sample());
        }
    }

    require(vnni::gemv_reference(d, weights, x, gold));
    const double flops = 2.0 * static_cast<double>(weights.size() * d.tokens);
    const double bytes = static_cast<double>(weights.size() * sizeof(vnni::bf16)
        + x.size() * sizeof(T) + y.size() * sizeof(float));
    const std::size_t repetitions = cold ? 1 : (1u << 24) / (weights.size() * d.tokens);
    std::printf("\n%s  rows=%zu K=%zu M=%zu X=%s  calls/sample=%zu\n",
                cold ? "cold-DRAM" : "L2", d.rows, d.k, d.tokens,
                std::is_same_v<T, float> ? "FP32" : "BF16", repetitions);
    std::printf("%-14s %11s %10s %10s %10s %10s %12s\n", "kernel", "us/call",
                "GFLOP/s", "GB/s", "vs scalar", "vs 1acc", "max_rel_err");

    std::array<double, cases.size()> medians{};
    for (std::size_t j = 0; j < cases.size(); ++j) {
        const auto [impl, name] = cases[j];
        const auto call = [&]() {
            require(vnni::gemv(d, weights, x, y, impl));
            std::atomic_signal_fence(std::memory_order_seq_cst);
        };
        call();
        std::array<double, 7> samples{};
        for (auto& ns : samples) {
            if (cold) {
                flush_lines(weights);
                flush_lines(x);
            }
            const auto start = clock_type::now();
            for (std::size_t n = 0; n < repetitions; ++n) {
                call();
            }
            const auto elapsed = clock_type::now() - start;
            ns = std::chrono::duration<double, std::nano>(elapsed).count() /
                 static_cast<double>(repetitions);
        }
        std::sort(samples.begin(), samples.end());
        const auto ns = medians[j] = samples[samples.size() / 2];
        double worst = 0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double diff = std::abs(y[i] - gold[i]);
            const double error = diff == 0.0 ? 0.0 : diff / std::abs(gold[i]);
            if (!(error <= 1e-5)) {
                std::fprintf(stderr, "%s output %zu failed parity, relative error %.9g\n",
                             name, i, error);
                std::exit(EXIT_FAILURE);
            }
            worst = (std::max)(worst, error);
        }
        std::printf("%-14s %11.3f %10.2f %10.2f %9.2fx ", name, ns / 1000.0,
                    flops / ns, bytes / ns, medians[0] / ns);
        if (j == 0) {
            std::printf("%10s", "-");
        } else {
            std::printf("%9.2fx", medians[1] / ns);
        }
        std::printf(" %12.3g\n", worst);
    }
}

} // namespace

int main() {
    if (!vnni::has_avx2_fma()) {
        std::fprintf(stderr, "Benchmark requires an AVX2+FMA build and processor.\n");
        return EXIT_FAILURE;
    }
    std::printf("Single thread, median of 7 samples, 2 FLOPs/MAC, logical GB/s\n");
    for (const bool cold : {false, true}) {
        for (std::size_t tokens : {1u, 8u}) {
            const vnni::shape dims = cold ? vnni::shape{2304, 5120, tokens}
                                          : vnni::shape{128, 1024, tokens};
            run<float>(dims, cold);
            run<vnni::bf16>(dims, cold);
        }
    }
}
