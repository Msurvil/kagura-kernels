#include "avx_iq2xs/iq2xs.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

using namespace avx_iq2xs;

namespace {

const char* name(Backend backend) {
    switch (backend) {
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVXVNNI: return "AVX-VNNI";
    default: return "Auto";
    }
}

MatrixView fill(std::vector<BlockIQ2XS>& data, std::size_t rows, std::size_t cols,
                std::mt19937& rng) {
    data.resize(rows * cols / QK_K);
    const float base = 1.0f / (42 * std::sqrt(static_cast<float>(cols)));
    for (auto& b : data) {
        b.d = fp32_to_fp16(base * (0.75f + static_cast<float>(rng() % 513) / 1024));
        for (auto& q : b.qs)
            q = static_cast<std::uint16_t>(rng());
        for (auto& scale : b.scales)
            scale = static_cast<std::uint8_t>(rng());
    }
    return {std::as_bytes(std::span(data)), rows, cols, cols / QK_K * sizeof(BlockIQ2XS)};
}

void benchmark(std::size_t h, std::size_t i, int iterations) {
    std::mt19937 rng(1729);
    std::vector<BlockIQ2XS> gate, up, down;
    const ExpertView expert{fill(gate, i, h, rng), fill(up, i, h, rng), fill(down, h, i, rng)};
    const double bytes = static_cast<double>(3 * i * h / QK_K * sizeof(BlockIQ2XS));
    std::vector<float> input(h * max_batch);
    for (float& x : input)
        x = std::uniform_real_distribution<float>(-1, 1)(rng);

    for (std::size_t m : {1, 4, 5, 8}) {
        std::vector<float> output(m * h), reference;
        std::vector<std::byte> scratch(scratch_bytes(expert, m));
        double scalar_ms = 0;
        for (auto backend : {Backend::Scalar, Backend::AVX2, Backend::AVXVNNI}) {
            if (!available(backend))
                continue;
            auto invoke = [&] {
                if (forward(expert, input, output, m, scratch, backend) != Status::Ok) {
                    std::fprintf(stderr, "forward failed\n");
                    std::exit(1);
                }
            };
            invoke();
            if (backend == Backend::Scalar)
                reference = output;
            if (output != reference) {
                std::fprintf(stderr, "backend mismatch\n");
                std::exit(1);
            }
            std::vector<double> timings(iterations);
            for (double& dt : timings) {
                const auto start = std::chrono::steady_clock::now();
                invoke();
                dt = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
            }
            std::sort(timings.begin(), timings.end());
            const auto ms = (timings[(iterations - 1) / 2] + timings[iterations / 2]) * 0.5;
            if (backend == Backend::Scalar)
                scalar_ms = ms;
            std::printf("%5zu %5zu %2zu  %-9s %11.3f %9.3f %8.2fx\n", h, i, m, name(backend),
                        ms, bytes / (ms * 1e6), scalar_ms / ms);
            std::fflush(stdout);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int iterations = 7;
    if (argc > 1) {
        const std::string_view arg = argv[1];
        const auto end = arg.data() + arg.size();
        const auto result = std::from_chars(arg.data(), end, iterations);
        if (argc != 2 || result.ec != std::errc{} || result.ptr != end || iterations < 1) {
            std::fprintf(stderr, "Usage: bench_iq2xs [positive_iterations]\n");
            return 1;
        }
    }
    std::printf("Single-thread full forward, median of %d, auto selects %s\n",
                iterations, name(best_backend()));
    for (auto b : {Backend::AVX2, Backend::AVXVNNI})
        if (!available(b))
            std::printf("%s unavailable\n", name(b));
    std::puts("    H     I  M  Backend     ms/expert      GB/s   speedup");
    benchmark(2048, 1024, iterations);
    benchmark(5120, 2304, iterations);
}
