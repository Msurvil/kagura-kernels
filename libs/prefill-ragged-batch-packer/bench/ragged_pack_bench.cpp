#include "ragged/pack.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace bench {

constexpr std::array<ragged::index, 16> lengths{
    32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 768, 1024, 2048};
constexpr std::size_t width = 512;
constexpr std::size_t max_len = 2048;
constexpr std::size_t batch = lengths.size();
constexpr std::size_t padded_rows = batch * max_len;
using offsets = std::array<ragged::index, batch + 1>;

void check(ragged::status value) {
    if (value != ragged::status::ok) {
        std::fprintf(stderr, "Unexpected packer status %d\n", static_cast<int>(value));
        std::exit(EXIT_FAILURE);
    }
}

template<class F>
double median_us(F call, ragged::backend mode, int iterations) {
    using clock = std::chrono::steady_clock;
    for (int i = 0; i < 3; ++i) bench::check(call(mode));
    std::array<double, 9> samples{};
    for (double& sample : samples) {
        const auto start = clock::now();
        for (int i = 0; i < iterations; ++i) bench::check(call(mode));
        const auto elapsed = clock::now() - start;
        sample = std::chrono::duration<double, std::micro>(elapsed).count() / iterations;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template<class F>
void report(const char* format, const char* operation, std::size_t bytes, int iterations, F call) {
    const double scalar = bench::median_us(call, ragged::backend::scalar, iterations);
    const double kb = static_cast<double>(bytes) / 1000.0;
    std::printf("%-13s %-7s %11.3f %11.2f", format, operation, scalar, kb / scalar);
    if (ragged::avx2_available()) {
        const double simd = bench::median_us(call, ragged::backend::avx2, iterations);
        std::printf(" %11.3f %11.2f %7.2fx", simd, kb / simd, scalar / simd);
    }
    std::printf("\n");
}

template<class Outer, class Packed>
void run(const char* format, const offsets& cu) {
    const auto count = static_cast<std::size_t>(cu.back()) * width;
    constexpr auto traffic = sizeof(Outer) + sizeof(Packed);
    std::vector<Outer> source(padded_rows * width), target(padded_rows * width);
    std::vector<Packed> packed(count);
    std::vector<Outer> last(batch * width);
    for (std::size_t i = 0; i < source.size(); ++i) {
        if constexpr (std::is_same_v<Outer, float>) {
            const int v = static_cast<int>((i * 313U + i / 7) % 4096) - 2048;
            source[i] = static_cast<float>(v) * 0.03125f;
        } else {
            source[i] = static_cast<Outer>(i * 313U + i / 7);
        }
    }
    bench::report(format, "pack", count * traffic, 5, [&](ragged::backend mode) {
        return ragged::pack_padded<Outer, Packed>(cu, width, max_len, source, packed, {mode, 0.25f});
    });
    bench::report(format, "unpack", count * traffic, 5, [&](ragged::backend mode) {
        return ragged::unpack_padded<Packed, Outer>(cu, width, max_len, packed, target, {mode, 0.25f});
    });
    bench::report(format, "last", batch * width * traffic, 1000, [&](ragged::backend mode) {
        return ragged::unpack_last<Packed, Outer>(cu, width, packed, last, {mode, 0.25f});
    });

    // Check the final rows against the full unpack outside the timed intervals.
    for (std::size_t b = 0; b < batch; ++b) {
        const auto base = (b * max_len + lengths[b] - 1) * width;
        for (std::size_t j = 0; j < width; ++j) {
            if (last[b * width + j] != target[base + j]) {
                std::fprintf(stderr, "Last row mismatch in request %zu\n", b);
                std::exit(EXIT_FAILURE);
            }
        }
    }
}

void savings(std::size_t total) {
    const auto metadata = (batch + 1 + 2 * total) * sizeof(ragged::index);
    std::printf("B=%zu  D=%zu  lengths=%d..%d  tokens=%zu/%zu  tensor savings=%.2f%%\n",
                batch, width, lengths.front(), lengths.back(), total, padded_rows,
                100.0 * (1.0 - static_cast<double>(total) / padded_rows));
    std::printf("Including %zu bytes of offsets and maps:\n", metadata);
    for (std::size_t size : {sizeof(ragged::bf16), sizeof(ragged::fp8_e4m3)}) {
        const auto before = padded_rows * width * size;
        const auto after = total * width * size + metadata;
        std::printf("  %s  %zu -> %zu bytes  effective savings=%.2f%%\n",
                    size == 2 ? "BF16" : "FP8 ", before, after,
                    100.0 * (1.0 - static_cast<double>(after) / before));
    }
}

} // namespace bench

int main() {
    bench::offsets cu{};
    bench::check(ragged::build_offsets(bench::lengths, cu));
    bench::savings(static_cast<std::size_t>(cu.back()));
    std::printf("Median of 9 samples, 5 calls/sample (1000 for last), live reads + writes\n");
    std::printf("Outer/packed  Op        Scalar us        GB/s");
    if (ragged::avx2_available()) {
        std::printf("     AVX2 us        GB/s  Speedup");
    } else {
        std::printf("  (AVX2 unavailable)");
    }
    std::printf("\n");
    bench::run<ragged::bf16, ragged::bf16>("BF16/BF16", cu);
    bench::run<ragged::fp8_e4m3, ragged::fp8_e4m3>("FP8/FP8", cu);
    bench::run<float, ragged::bf16>("FP32/BF16", cu);
    bench::run<float, ragged::fp8_e4m3>("FP32/FP8", cu);
}
