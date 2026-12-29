#include <rope/rope.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {

constexpr std::size_t heads = 32;
constexpr std::size_t dim = 128;
constexpr std::size_t context = 131072;
constexpr std::size_t samples = 7;

template<class T>
void measure(const rope::Cache& cache, const char* type, rope::Layout layout, std::size_t tokens,
             double& checksum) {
    const rope::Batch batch{tokens, heads, layout, context - tokens};
    const auto count = tokens * heads * dim;
    const auto repetitions = std::max<std::size_t>(1, (1u << 22) / count);
    std::vector<T> src(count), dst(count);
    std::uint32_t seed = 12345;
    for (auto& value : src) {
        seed = 1664525u * seed + 1013904223u;
        value = static_cast<T>(static_cast<float>(seed >> 8) * 0x1p-23f - 1.0f);
    }

    const auto time_batch = [&](rope::Backend backend) {
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < repetitions; ++i) {
            rope::rotate(cache, batch, src, dst, backend);
        }
        const auto end = std::chrono::steady_clock::now();
        checksum += static_cast<float>(dst[count / 3]);
        const std::chrono::duration<double, std::micro> elapsed = end - begin;
        return elapsed.count() / static_cast<double>(repetitions);
    };

    rope::rotate(cache, batch, src, dst, rope::Backend::scalar);
    rope::rotate(cache, batch, src, dst, rope::Backend::avx2);
    std::array<double, samples> scalar{}, avx2{};
    for (std::size_t i = 0; i < samples; ++i) {
        if (i % 2 == 0) {
            scalar[i] = time_batch(rope::Backend::scalar);
            avx2[i] = time_batch(rope::Backend::avx2);
        } else {
            avx2[i] = time_batch(rope::Backend::avx2);
            scalar[i] = time_batch(rope::Backend::scalar);
        }
    }
    std::sort(scalar.begin(), scalar.end());
    std::sort(avx2.begin(), avx2.end());
    const double s = scalar[samples / 2];
    const double v = avx2[samples / 2];
    const double bytes = static_cast<double>(2 * count * sizeof(T));
    const auto* name = layout == rope::Layout::interleaved ? "interleaved" : "half_split";
    std::printf("%-4s %-11s %4zu %12.2f %11.2f %12.2f %11.2f %7.2fx\n",
                type, name, tokens, s, bytes / (s * 1000), v, bytes / (v * 1000), s / v);
}

} // namespace

int main() {
    if (!rope::avx2_available()) {
        std::puts("Benchmark skipped because this build or host lacks AVX2/FMA.");
        return 0;
    }
    const rope::Cache cache({dim, 10000, 4096, context, rope::Scaling::yarn});
    std::printf("YaRN, %zu heads, dim %zu, out of place, median of %zu samples\n",
                heads, dim, samples);
    std::puts("type layout         T    scalar us scalar GB/s      AVX2 us   AVX2 GB/s  speedup");
    double checksum = 0.0;
    for (auto layout : {rope::Layout::interleaved, rope::Layout::half_split}) {
        for (std::size_t tokens = 64; tokens <= 4096; tokens *= 2) {
            measure<float>(cache, "FP32", layout, tokens, checksum);
            measure<rope::BFloat16>(cache, "BF16", layout, tokens, checksum);
        }
    }
    std::printf("Checksum %.8f\n", checksum);
}
