// SPDX-License-Identifier: MIT
#include "avx_bf16_gemm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {
using namespace avx_bf16;
using std::size_t;
using bf16 = std::uint16_t;

template<class Function>
double median_ms(Function run) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 3> times{};
    run(); // Warm the dispatch, data, and packed panels.
    for (auto& ms : times) {
        const auto start = Clock::now();
        run();
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[1];
}

void measure(size_t m, size_t n, size_t k, bool trans_b) {
    std::vector<bf16> a(m * k), b(n * k);
    std::vector<float> ref(m * n), out(m * n);
    std::vector<std::byte> scratch(gemm_bf16_scratch_bytes());
    std::uint32_t state = 42;
    auto sample = [&]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<bf16>(0x3c00u | ((state >> 16) & 0x83ffu));
    };
    std::generate(a.begin(), a.end(), sample);
    for (size_t p = 0; p < k; ++p)
        for (size_t j = 0; j < n; ++j)
            b[trans_b ? j * k + p : p * n + j] = sample();

    auto time = [&](Backend backend, float* c) {
        return median_ms([&]() {
            const Status status = gemm_bf16(m, n, k, 1, a.data(), k, b.data(), trans_b ? k : n,
                                            0, c, n, scratch.data(), scratch.size(),
                                            false, trans_b, backend);
            if (status != Status::Success) {
                std::fprintf(stderr, "GEMM failed (%d)\n", static_cast<int>(status));
                std::exit(1);
            }
        });
    };

    const double mflops = 2.0 * static_cast<double>(m * n * k) / 1.0e6;
    std::printf("M=%zu N=%zu K=%zu  %s\n", m, n, k, trans_b ? "NT" : "NN");
    std::fflush(stdout);
    const double scalar_ms = time(Backend::Scalar, ref.data());
    std::printf("  Scalar  %9.3f ms  %7.2f GFLOP/s\n", scalar_ms, mflops / scalar_ms);
    if (!avx2_available()) {
        std::puts("  AVX2/FMA unavailable");
        return;
    }
    const double simd_ms = time(Backend::AVX2, out.data());
    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "Bitwise validation failed\n");
        std::exit(1);
    }
    std::printf("  AVX2    %9.3f ms  %7.2f GFLOP/s  %.1fx  bitwise match\n",
                simd_ms, mflops / simd_ms, scalar_ms / simd_ms);
}

} // namespace

int main(int argc, char** argv) {
    const bool trans_b = argc == 2 && std::string_view(argv[1]) == "--trans-b";
    if (argc != 1 && !trans_b) {
        std::fprintf(stderr, "Usage: bench_bf16_gemm [--trans-b]\n");
        return 1;
    }
    std::puts("Single thread, alpha=1, beta=0, one warmup, median of three calls");
    measure(64, 4096, 4096, trans_b);
    measure(256, 2048, 2048, trans_b);
    return 0;
}
