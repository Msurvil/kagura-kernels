#include "fp_cvt/convert.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using fp_cvt::backend;
using fp_cvt::format;
using fp_cvt::storage_t;

constexpr std::size_t input_bytes = 16u * 1024 * 1024;
constexpr unsigned samples = 5;
constexpr unsigned short_calls = 100000;
constexpr std::array names{"FP32", "FP16", "BF16", "E4M3", "E5M2"};

double time_calls(format from, const void* src, format to, void* dst, std::size_t count,
                  backend path, unsigned calls) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    for (unsigned i = 0; i < calls; ++i) {
        if (!fp_cvt::convert(from, src, to, dst, count, path)) {
            std::fputs("Conversion unavailable\n", stderr);
            std::exit(EXIT_FAILURE);
        }
    }
    const auto elapsed = std::chrono::duration<double, std::nano>(clock::now() - start);
    return elapsed.count() / calls;
}

double median(std::array<double, samples> measurements) {
    std::sort(measurements.begin(), measurements.end());
    return measurements[samples / 2];
}

template<format From, format To>
void measure(const std::vector<storage_t<From>>& input) {
    const auto n = input.size();
    const bool simd = fp_cvt::avx2_available();
    std::vector<storage_t<To>> scalar(n), fast(simd ? n : 0);
    const auto run = [&](backend path, std::size_t count, unsigned calls) {
        auto* out = path == backend::scalar ? scalar.data() : fast.data();
        return time_calls(From, input.data(), To, out, count, path, calls);
    };
    run(backend::scalar, n, 1);
    if (simd) {
        run(backend::avx2, n, 1);
        if (std::memcmp(scalar.data(), fast.data(), n * sizeof(storage_t<To>)) != 0) {
            std::fputs("Benchmark output mismatch\n", stderr);
            std::exit(EXIT_FAILURE);
        }
    }

    std::array<double, samples> baseline{}, vectorized{}, latency{};
    for (unsigned i = 0; i < samples; ++i) {
        // Alternate which implementation gets the first pass.
        if (simd && i % 2) vectorized[i] = run(backend::avx2, n, 1);
        baseline[i] = run(backend::scalar, n, 1);
        if (simd && i % 2 == 0) vectorized[i] = run(backend::avx2, n, 1);
        latency[i] = run(simd ? backend::avx2 : backend::scalar, 8, short_calls);
    }
    const auto scalar_ns = median(baseline);
    const auto fast_ns = simd ? median(vectorized) : scalar_ns;
    const auto rate = static_cast<double>(n) / fast_ns;
    const auto bytes = sizeof(storage_t<From>) + sizeof(storage_t<To>);
    std::printf("%-4s -> %-4s %12.3f %11.3f %10.2f %10.2f %9.2f\n",
                names[static_cast<unsigned>(From)], names[static_cast<unsigned>(To)],
                static_cast<double>(n) / scalar_ns, rate, rate * bytes, scalar_ns / fast_ns,
                median(latency));
    std::fflush(stdout);
}

template<format From>
void measure_source() {
    std::vector<storage_t<From>> input(input_bytes / sizeof(storage_t<From>));
    std::uint32_t state = 0x213584abu;
    for (auto& x : input) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const auto value = static_cast<float>(static_cast<int>(state >> 8) - 8388608) * 0x1p-20f;
        x = fp_cvt::convert_one<From, format::fp32>(value);
    }
    if constexpr (From != format::fp32) measure<From, format::fp32>(input);
    if constexpr (From != format::fp16) measure<From, format::fp16>(input);
    if constexpr (From != format::bf16) measure<From, format::bf16>(input);
    if constexpr (From != format::e4m3) measure<From, format::e4m3>(input);
    if constexpr (From != format::e5m2) measure<From, format::e5m2>(input);
}

} // namespace

int main() {
    std::printf("16 MiB input, median of %u runs, %u hot calls per latency sample\n",
                samples, short_calls);
    std::puts(fp_cvt::avx2_available() ? "Selected AVX2 + F16C" : "Selected scalar fallback");
    std::puts("Pair         Scalar Gval/s      Gval/s       GB/s    Speedup      ns/8");
    measure_source<format::fp32>();
    measure_source<format::fp16>();
    measure_source<format::bf16>();
    measure_source<format::e4m3>();
    measure_source<format::e5m2>();
}
