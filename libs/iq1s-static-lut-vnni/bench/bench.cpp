// SPDX-License-Identifier: MIT
#include "../support/sample.hpp"

#include <immintrin.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace {

using namespace iq1s;
using Clock = std::chrono::steady_clock;
constexpr std::size_t pool_bytes = 128 * 1024 * 1024;
constexpr std::size_t passes = 3;

void check(Status status) {
    if (status != Status::ok) {
        std::fprintf(stderr, "expert evaluation failed (%d)\n", int(status));
        std::exit(EXIT_FAILURE);
    }
}

void flush_weights(const std::vector<sample::Expert>& pool) {
    // One address in every weight cache line, including the last partial line.
    for (const auto& expert : pool) {
        const auto bytes = std::as_bytes(std::span(expert.weights));
        for (std::size_t i = 0; i < bytes.size(); i += 64) _mm_clflush(bytes.data() + i);
        _mm_clflush(&bytes.back());
    }
    _mm_mfence();
}

void compare(const std::vector<sample::Expert>& pool, std::size_t m, Kernel base, Kernel opt) {
    const auto h = pool.front().h;
    const auto bytes = pool.front().weights.size() * sizeof(BlockIQ1S);
    const auto x = sample::inputs(h * m, 311);
    std::vector<std::byte> scratch(scratch_bytes(pool.front().view(), m));
    std::vector<float> y(h * m), oracle(h * m), baseline(h * m);
    check(forward_fp32(pool.front().view(), m, x, oracle, scratch));
    check(forward(pool.front().view(), m, x, baseline, scratch, base));
    check(forward(pool.front().view(), m, x, y, scratch, opt));
    const double cosine = sample::min_cosine(y, oracle, h);
    if (std::memcmp(y.data(), baseline.data(), y.size() * sizeof(float)) != 0 || cosine < 0.9995) {
        std::fprintf(stderr, "accuracy failure, M=%zu cosine=%.9f\n", m, cosine);
        std::exit(EXIT_FAILURE);
    }

    const std::array kernels{base, opt};
    std::array<std::array<double, passes>, 2> times{};
    for (std::size_t p = 0; p < passes; ++p) {
        for (unsigned turn = 0; turn < 2; ++turn) {
            const auto variant = (p + turn) % 2;
            const auto kernel = kernels[variant];
            flush_weights(pool);
            const auto start = Clock::now();
            for (const auto& expert : pool) {
                check(forward(expert.view(), m, x, y, scratch, kernel));
            }
            const auto end = Clock::now();
            const auto ms = std::chrono::duration<double, std::milli>(end - start);
            times[variant][p] = ms.count() / double(pool.size());
        }
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    for (unsigned v = 0; v < 2; ++v) {
        const double ms = times[v][passes / 2];
        const double gbps = double(bytes) / (1e6 * ms);
        std::printf("%2zu  %-27s %10.4f %8.3f %12.9f %7.3fx\n",
                    m, name(kernels[v]), ms, gbps, cosine, times[0][passes / 2] / ms);
    }
    std::fflush(stdout);
}

void benchmark(std::size_t h, std::size_t i) {
    const auto bytes = 3 * h * i / QK_K * sizeof(BlockIQ1S);
    const auto count = (pool_bytes + bytes - 1) / bytes;
    std::vector<sample::Expert> pool;
    pool.reserve(count);
    for (std::size_t n = 0; n < count; ++n)
        pool.emplace_back(h, i, 7303 + static_cast<unsigned>(n));
    std::printf("\nH=%zu I=%zu, %zu distinct experts (%.1f MiB)\n", h, i, count,
                double(count * bytes) / (1024 * 1024));
    std::printf(" M  %-27s %10s %8s %12s %8s\n", "kernel", "ms/expert", "GB/s", "cosine", "speedup");
    for (unsigned pair : {0u, 2u}) {
        const Kernel base = sample::kernels[pair], opt = sample::kernels[pair + 1];
        if (!supported(base)) {
            std::printf("Skipping %s and %s (unsupported on this CPU)\n", name(base), name(opt));
            continue;
        }
        for (std::size_t m : {1u, 4u, 5u, 8u}) compare(pool, m, base, opt);
    }
}

} // namespace

int main() {
    if (!iq1s::supported(iq1s::Kernel::AVX2_Baseline)) {
        std::fprintf(stderr, "AVX2 support required\n");
        return EXIT_FAILURE;
    }
    std::printf("Single thread, median of %zu cold weight sweeps (CLFLUSH outside timing).\n", passes);
    std::puts("GB/s counts compressed weights once. Cosine is the first expert's worst token.");
    benchmark(2048, 1024);
    benchmark(5120, 2304);
}
