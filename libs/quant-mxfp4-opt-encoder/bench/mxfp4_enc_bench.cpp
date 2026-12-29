#include <mxfp4/mxfp4.hpp>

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

constexpr std::size_t rows = 5120;
constexpr std::size_t columns = 2304;
constexpr std::size_t elements = rows * columns;
constexpr std::size_t blocks = elements / mxfp4::block_size;
constexpr std::size_t repetitions = 5;
constexpr std::uint32_t seed = 20261229;

void generate(std::span<float> values, std::span<float> weights) {
    std::mt19937 rng(seed);
    for (std::size_t i = 0; i < values.size(); ++i) {
        // Doubling the amplitude has probability 1/8 per step, giving a
        // power-law tail. All conversions and scale factors are exact.
        const int sample = static_cast<int>(rng() >> 8) - (1 << 23);
        const int exponent = std::countr_zero(static_cast<std::uint32_t>(rng())) / 3;
        values[i] = std::ldexp(static_cast<float>(sample), exponent - 23);
        weights[i] = static_cast<float>(1u << (rng() & 7u));
    }
}

template<class F>
double median_seconds(F execute) {
    using Clock = std::chrono::steady_clock;
    if (!execute()) std::abort();
    std::array<double, repetitions> samples{};
    for (double& t : samples) {
        const auto start = Clock::now();
        if (!execute()) std::abort();
        t = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[repetitions / 2];
}

struct Quality {
    double sqnr;
    double weighted_sqnr;
    double cosine;
};

Quality measure(std::span<const float> x, std::span<const float> y, std::span<const float> w) {
    double xx = 0, xy = 0, yy = 0, loss = 0, weighted_xx = 0, weighted_loss = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double a = x[i], b = y[i], d = a - b;
        xx += a * a;
        xy += a * b;
        yy += b * b;
        loss += d * d;
        weighted_xx += w[i] * a * a;
        weighted_loss += w[i] * d * d;
    }
    return {10 * std::log10(xx / loss), 10 * std::log10(weighted_xx / weighted_loss),
            xy / std::sqrt(xx * yy)};
}

} // namespace

int main(int argc, char** argv) {
    using mxfp4::Mode;
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::fprintf(stderr, "Usage: mxfp4_enc_bench [--scalar]\n");
        return 1;
    }
    const auto backend = argc == 2 ? mxfp4::Backend::Scalar : mxfp4::Backend::Auto;
    std::vector<float> x(elements), w(elements), y(elements);
    std::vector<mxfp4::Block> encoded(blocks);
    ::generate(x, w);
    std::printf("%zu x %zu FP32, %s, seed %u, median of %zu, GB/s based on FP32 bytes\n",
                rows, columns, argc == 1 && mxfp4::avx2_available() ? "AVX2" : "scalar",
                seed, repetitions);
    std::puts("mode                   enc ms   ns/block   enc GB/s   dec ms   dec GB/s   SQNR dB   wSQNR dB   cosine");
    constexpr double gb = static_cast<double>(elements * sizeof(float)) / 1e9;
    struct Case { Mode mode; const char* name; };
    constexpr Case cases[]{
        {Mode::AbsMax, "AbsMax"}, {Mode::MseOptimal, "MseOptimal"},
        {Mode::ImportanceWeighted, "ImportanceWeighted"},
        {Mode::StochasticRounding, "StochasticRounding"}
    };
    for (auto [mode, name] : cases) {
        const auto weights = mode == Mode::ImportanceWeighted
                           ? std::span<const float>(w) : std::span<const float>{};
        const mxfp4::Options options{mode, backend, seed};
        const double encode_time = ::median_seconds([&] {
            return mxfp4::encode(x, encoded, options, weights);
        });
        const double decode_time = ::median_seconds([&] {
            return mxfp4::decode(encoded, y, backend);
        });
        const auto quality = ::measure(x, y, w);
        std::printf("%-20s %8.3f %10.2f %10.3f %8.3f %10.3f %9.4f %10.4f %10.7f\n",
                    name, encode_time * 1e3, encode_time * 1e9 / blocks, gb / encode_time,
                    decode_time * 1e3, gb / decode_time,
                    quality.sqnr, quality.weighted_sqnr, quality.cosine);
    }
}
