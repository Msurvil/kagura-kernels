// SPDX-License-Identifier: MIT
#include <tq1/tq1.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace tq1;
using Clock = std::chrono::steady_clock;

void benchmark(std::size_t n, std::size_t k, Backend backend) {
    const auto blocks = k / block_size;
    std::vector<BlockTQ1> weights(n * blocks);
    std::vector<BlockQ8> activations(max_batch * blocks);
    std::vector<float> y(max_batch * n);
    std::vector<float> expected(max_batch * n);
    std::mt19937 random(158);
    for (auto& block : weights) {
        std::int8_t trits[block_size];
        for (auto& t : trits)
            t = static_cast<std::int8_t>(static_cast<int>(random() % 3) - 1);
        pack_tq1(trits, block, static_cast<float>(1 + random() % 64) / 128.0f);
    }
    for (auto& block : activations) {
        for (auto& x : block.qs)
            x = static_cast<std::int8_t>(static_cast<int>(random() % 256) - 128);
        block.d = static_cast<float>(1 + random() % 64) / 2048.0f;
    }

    if (!gemv_tq1_q8(weights.data(), activations.data(), expected.data(),
                     max_batch, n, k, Backend::Scalar)) std::abort();

    for (const std::size_t m : {1u, 4u, 8u, 16u}) {
        auto run = [&] {
            if (!gemv_tq1_q8(weights.data(), activations.data(), y.data(), m, n, k, backend))
                std::abort();
        };
        run();
        if (!std::equal(y.data(), y.data() + m * n, expected.data())) {
            std::fprintf(stderr, "Mismatch against Scalar for N=%zu K=%zu M=%zu\n", n, k, m);
            std::exit(1);
        }
        // Calibrate for >= 5 ms per sample even on fast hosts.
        int repeats = 1;
        for (;;) {
            const auto start = Clock::now();
            for (int i = 0; i < repeats; ++i) run();
            if (Clock::now() - start >= std::chrono::milliseconds(5)) break;
            repeats *= 2;
        }
        std::array<double, 11> times{};
        for (double& elapsed : times) {
            const auto start = Clock::now();
            for (int i = 0; i < repeats; ++i) run();
            elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
        }
        std::sort(times.begin(), times.end());
        const double ms = times[times.size() / 2];
        const double bytes = static_cast<double>(weights.size() * sizeof(BlockTQ1));
        const double ops = 2.0 * static_cast<double>(m * n * k);
        const double checksum = std::accumulate(y.data(), y.data() + m * n, 0.0);
        std::printf("%6zu %6zu %3zu %10.3f %10.3f %10.2f %13.3f\n",
                    n, k, m, ms, bytes / (ms * 1e6), ops / (ms * 1e6), checksum);
    }
}
}  // namespace

int main(int argc, char** argv) {
    Backend selected = best_backend();
    if (argc == 2) {
        const std::string_view name = argv[1];
        if (name == "scalar") selected = Backend::Scalar;
        else if (name == "avx2") selected = Backend::AVX2;
        else if (name == "avx-vnni") selected = Backend::AVXVNNI;
        else if (name != "auto") selected = Backend::Auto;
    }
    if (argc > 2 || selected == Backend::Auto) {
        std::fprintf(stderr, "Usage: bench_tq1 [auto|scalar|avx2|avx-vnni]\n");
        return 1;
    }
    if (!backend_available(selected)) {
        std::fprintf(stderr, "%s unavailable\n", backend_name(selected));
        return 1;
    }
    std::printf("%s, median of 11 warm samples, packed weight GB/s, effective GOPS\n",
                backend_name(selected));
    std::puts("     N      K   M         ms       GB/s       GOPS      checksum");
    benchmark(4096, 4096, selected);
    benchmark(5120, 2304, selected);
}
