#include "simd_cosine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace simd_cosine;
using std::size_t;
constexpr size_t q = 16, k = 10;
constexpr size_t samples = 7;

template <class Run>
void measure(size_t n, size_t d, bool quantized, Run run) {
    using Clock = std::chrono::steady_clock;
    std::vector<Neighbor> results(q * k);
    if (run(results.data()) != k) std::abort(); // warm up
    std::array<double, samples> times{};
    size_t checksum = 0;
    for (auto& elapsed : times) {
        const auto start = Clock::now();
        const size_t width = run(results.data());
        const auto end = Clock::now();
        elapsed = std::chrono::duration<double>(end - start).count();
        if (width != k) std::abort();
        for (const auto& hit : results) checksum += hit.id;
    }
    std::sort(times.begin(), times.end());
    const double seconds = times[samples / 2] / q;
    const double giga_ops = static_cast<double>(2 * n * d) / 1e9;
    const size_t bytes = quantized ? n * (d + sizeof(float)) : n * d * sizeof(float);
    std::printf("%5zu x %4zu  %4s  %9.1f us/query  %7.2f %-7s  %7.2f GB/s  checksum %zu\n",
                n, d, quantized ? "INT8" : "FP32", seconds * 1e6,
                giga_ops / seconds, quantized ? "GOP/s" : "GFLOP/s",
                static_cast<double>(bytes) / 1e9 / seconds, checksum);
}

void benchmark(size_t n, size_t d, Backend mode) {
    std::mt19937 rng(42);
    std::vector<float> data((n + q) * d);
    for (auto& x : data) {
        x = static_cast<float>(static_cast<int>(rng() >> 8) - 8388608);
    }
    l2_normalize_rows_f32(data.data(), n + q, d, mode);
    std::vector<std::int8_t> codes(data.size());
    std::vector<float> scales(n + q);
    quantize_embeddings_i8(data.data(), n + q, d, codes.data(), scales.data(), mode);
    measure(n, d, false, [&](Neighbor* out) {
        return topk_cosine_search_f32(data.data(), data.data() + n * d, n, q, d, k, out, mode);
    });
    measure(n, d, true, [&](Neighbor* out) {
        return topk_cosine_search_i8(codes.data(), scales.data(), codes.data() + n * d,
                                      scales.data() + n, n, q, d, k, out, mode);
    });
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::fprintf(stderr, "Usage: bench_cosine_search [--scalar]\n");
        return EXIT_FAILURE;
    }
    const auto mode = argc == 2 ? Backend::Scalar : Backend::Auto;
    std::printf("%s, Q=%zu, K=%zu, median of %zu batches, effective database GB/s\n",
                resolve_backend(mode) == Backend::AVX2 ? "AVX2 + FMA" : "Scalar", q, k, samples);
    benchmark(50000, 768, mode);
    benchmark(20000, 1536, mode);
}
