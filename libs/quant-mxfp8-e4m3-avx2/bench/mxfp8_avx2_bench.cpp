#include <mxfp8/mxfp8.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t rows = 5120;
constexpr std::size_t columns = 2304;
constexpr std::size_t tile = rows * columns;
constexpr std::size_t blocks_per_tile = tile / mxfp8::block_size;

template<class F>
double seconds(F operation) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const bool ok = operation();
    const auto stop = Clock::now();
    if (!ok) {
        std::fprintf(stderr, "Unexpected buffer length\n");
        std::exit(EXIT_FAILURE);
    }
    return std::chrono::duration<double>(stop - start).count();
}

struct Sample {
    double scalar_encode, vector_encode, scalar_decode, vector_decode;
};

void report(const char* kernel, double scalar, double vector, std::size_t blocks) {
    const double gb = static_cast<double>(blocks * mxfp8::block_size * sizeof(float)) / 1e9;
    std::printf("%-7s %8.3f %8.3f %8.2fx %12.2f %12.2f\n", kernel, gb / scalar,
                gb / vector, scalar / vector, scalar * 1e9 / blocks, vector * 1e9 / blocks);
}
} // namespace

int main(int argc, char** argv) {
    const bool full = argc == 2 && std::string_view(argv[1]) == "--blocks";
    if (argc != 1 && !full) {
        std::fprintf(stderr, "Usage: mxfp8_avx2_bench [--blocks]\n");
        return EXIT_FAILURE;
    }
    // Stream the large case through 160 rows of 2304 blocks per tile.
    // Generate a fresh tile outside the timed region of each pass.
    const std::size_t passes = full ? mxfp8::block_size : 5;
    std::mt19937 rng(12345u);
    std::vector<float> input(tile), ref(tile), out(tile);
    std::vector<mxfp8::Block> scalar(blocks_per_tile), vector(blocks_per_tile);
    std::vector<Sample> measured(passes);
    for (std::size_t pass = 0; pass <= passes; ++pass) {
        for (auto& x : input) {
            x = (static_cast<int>(rng() >> 8) - 8388608) * 0x1p-23f;
        }
        Sample t{};
        const auto run_scalar = [&] {
            t.scalar_encode = ::seconds([&] { return mxfp8::scalar::encode(input, scalar); });
            t.scalar_decode = ::seconds([&] { return mxfp8::scalar::decode(scalar, ref); });
        };
        const auto run_vector = [&] {
            t.vector_encode = ::seconds([&] { return mxfp8::avx2::encode(input, vector); });
            t.vector_decode = ::seconds([&] { return mxfp8::avx2::decode(vector, out); });
        };
        if (pass % 2 == 0) {
            run_scalar();
            run_vector();
        } else {
            run_vector();
            run_scalar();
        }
        if (scalar != vector || std::memcmp(ref.data(), out.data(), tile * sizeof(float)) != 0) {
            std::fprintf(stderr, "Codec disagreement on pass %zu\n", pass);
            return EXIT_FAILURE;
        }
        if (pass != 0) {
            measured[pass - 1] = t;
        }
    }
    const auto timing = [&](double Sample::*field) {
        if (full) {
            double sum = 0;
            for (const auto& t : measured) {
                sum += t.*field;
            }
            return sum;
        }
        std::ranges::sort(measured, {}, field);
        return measured[passes / 2].*field;
    };
    const auto blocks = full ? tile : blocks_per_tile;
    std::printf("%zu x %zu %s, %zu blocks, %s\n", rows, columns, full ? "blocks" : "values",
                blocks, full ? "32 tiles total" : "median of 5");
    std::puts("FP32 payload in GB/s and amortized ns/block");
    std::puts("kernel    scalar     AVX2   speedup    scalar ns      AVX2 ns");
    ::report("encode", timing(&Sample::scalar_encode), timing(&Sample::vector_encode), blocks);
    ::report("decode", timing(&Sample::scalar_decode), timing(&Sample::vector_decode), blocks);
}
