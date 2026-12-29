// SPDX-License-Identifier: MIT
#include "simd_hadamard_walsh.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {

using namespace shw;
using Clock = std::chrono::steady_clock;

void measure(std::size_t m, std::size_t n, Backend backend, bool rotate) {
    std::mt19937 rng(12345);
    std::vector<float> values(m * n);
    for (auto& v : values) v = static_cast<float>(rng() % 100001) / 50000.0f - 1.0f;
    std::vector<std::uint8_t> signs(n / 8);
    for (auto& v : signs) v = static_cast<std::uint8_t>(rng());

    const auto time_batch = [&](std::size_t iterations) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            const auto status = rotate
                ? randomized_hadamard_rotate_rows(values.data(), signs, m, n, backend)
                : fwht_f32_rows(values.data(), m, n, true, backend);
            if (status != Status::Ok) std::abort();
        }
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    };

    // Warm the same buffers and choose a sample duration well above timer noise.
    std::size_t iterations = 1;
    while (time_batch(iterations) < 3e6) iterations *= 2;
    std::array<double, 9> samples{};
    for (auto& sample : samples) sample = time_batch(iterations);
    std::sort(samples.begin(), samples.end());
    if (!std::isfinite(values.front())) std::abort();

    const double ns = samples[samples.size() / 2] / static_cast<double>(iterations * m);
    const double elements = static_cast<double>(n);
    const double gbps = 2 * sizeof(float) * elements / ns;
    const double gflops = elements * (std::countr_zero(n) + 1) / ns;
    std::printf("%-7s %3zu %5zu %10.2f %10.2f %10.2f\n",
                rotate ? "rotate" : "fwht", m, n, ns, gbps, gflops);
}

} // namespace

int main(int argc, char** argv) {
    Backend backend = Backend::Auto;
    if (argc > 1) {
        const std::string_view option = argv[1];
        if (argc == 2 && option == "--scalar") backend = Backend::Scalar;
        else if (argc == 2 && option == "--avx2") backend = Backend::AVX2;
        else {
            std::fprintf(stderr, "Usage: bench_fwht [--scalar|--avx2]\n");
            return 2;
        }
    }
    if (!backend_available(backend)) {
        std::fprintf(stderr, "Requested backend unavailable\n");
        return 1;
    }
    const auto selected = backend == Backend::Auto ? native_backend() : backend;
    std::printf("Backend %s, normalized in-place float32, median of 9 samples\n",
                selected == Backend::AVX2 ? "AVX2+FMA" : "scalar");
    std::printf("kernel    M     N     ns/row       GB/s    GFLOP/s\n");
    for (bool rotate : {false, true}) {
        for (std::size_t n : {64u, 128u, 256u, 1024u, 4096u}) {
            for (std::size_t m : {1u, 8u, 64u}) measure(m, n, backend, rotate);
        }
    }
}
