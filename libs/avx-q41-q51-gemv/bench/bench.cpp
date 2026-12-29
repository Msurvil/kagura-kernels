// SPDX-License-Identifier: MIT
#include "avx_q41_q51_gemv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace qgemv;

void require(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "Benchmark call failed\n");
        std::exit(EXIT_FAILURE);
    }
}

template<class F>
double median_ms(F run) {
    using Clock = std::chrono::steady_clock;
    auto time = [&](int repeats) {
        const auto begin = Clock::now();
        for (int i = 0; i < repeats; ++i) run();
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };
    run();
    int repeats = 1;
    while (time(repeats) < 8.0 && repeats < (1 << 20)) repeats *= 2;
    std::array<double, 9> times{};
    for (auto& t : times) t = time(repeats) / repeats;
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

template<class Weight>
void benchmark(std::size_t n, std::size_t k, Backend backend) {
    constexpr bool q4 = std::is_same_v<Weight, BlockQ4_1>;
    std::vector<Weight> w(n * k / QK);
    std::vector<float> input(max_batch * k);
    std::vector<BlockQ8_1> x(input.size() / QK);
    std::vector<float> y(max_batch * n);
    std::uint32_t state = 697;
    auto sample = [&]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const float shift = 1.5f * sample();
        for (std::size_t j = 0; j < k; ++j) input[j] = shift + sample();
        auto* row = w.data() + i * (k / QK);
        if constexpr (q4) require(quantize_q4_1(input.data(), row, k));
        else require(quantize_q5_1(input.data(), row, k));
    }
    std::generate(input.begin(), input.end(), sample);
    require(quantize_q8_1(input.data(), x.data(), input.size(), backend));
    for (std::size_t m : {1u, 4u, 8u, 16u}) {
        const double ms = median_ms([&] {
            require(gemm(w.data(), x.data(), y.data(), n, k, m, backend));
        });
        const double bytes = static_cast<double>(w.size() * sizeof(Weight));
        const double checksum = std::accumulate(y.data(), y.data() + m * n, 0.0);
        require(std::isfinite(checksum));
        std::printf("%s %5zu %5zu %3zu %10.3f %9.2f %13.3f\n",
                    q4 ? "Q4_1" : "Q5_1", n, k, m, ms, bytes / (ms * 1e6), checksum);
        std::fflush(stdout);
    }
}
}  // namespace

int main(int argc, char** argv) {
    const std::string_view name = argc == 2 ? argv[1] : "auto";
    Backend backend = best_backend();
    if (name == "scalar") backend = Backend::Scalar;
    else if (name == "avx2") backend = Backend::AVX2;
    else if (name == "avx-vnni") backend = Backend::AVX_VNNI;
    else if (name != "auto" || argc > 2) {
        std::fprintf(stderr, "Usage: bench_q41_q51 [auto|scalar|avx2|avx-vnni]\n");
        return EXIT_FAILURE;
    }
    if (!is_supported(backend)) {
        std::fprintf(stderr, "Unavailable backend: %s\n", backend_name(backend));
        return EXIT_FAILURE;
    }
    std::printf("%s, one thread, median of 9 trials, packed weights counted once per call\n",
                backend_name(backend));
    std::puts("type     N     K   M         ms      GB/s      checksum");
    benchmark<BlockQ4_1>(4096, 4096, backend);
    benchmark<BlockQ5_1>(4096, 4096, backend);
    benchmark<BlockQ4_1>(5120, 2304, backend);
    benchmark<BlockQ5_1>(5120, 2304, backend);
}
