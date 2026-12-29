#include "token_pack/tensors.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace token_pack;
using Clock = std::chrono::steady_clock;
constexpr std::size_t count = 100'000;
constexpr std::size_t repeats = 5;

std::vector<std::uint32_t> generate(bool power_law) {
    std::mt19937_64 rng(20260913);
    auto uniform = [&] { return static_cast<double>(rng() >> 11) * 0x1p-53; };
    std::vector<std::uint32_t> lengths(count);
    for (auto& length : lengths) {
        double sample;
        if (power_law) {
            // Invert the CDF for a density proportional to x^(-1.6).
            constexpr double exponent = -0.6;
            const double a = std::pow(128.0, exponent);
            const double b = std::pow(max_context, exponent);
            sample = std::pow(a + uniform() * (b - a), 1.0 / exponent);
        } else {
            const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
            const double gaussian = radius * std::cos(6.283185307179586 * uniform());
            sample = 1024.0 * std::exp(1.1 * gaussian);
        }
        length = static_cast<std::uint32_t>(
            std::clamp(std::round(sample), 1.0, static_cast<double>(max_context)));
    }
    return lengths;
}

template<class Operation>
double median_ms(Operation operation) {
    std::array<double, repeats> times{};
    operation();
    for (double& t : times) {
        const auto start = Clock::now();
        operation();
        t = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void run(bool power_law) {
    const auto lengths = generate(power_law);
    const auto tokens = std::accumulate(lengths.begin(), lengths.end(), std::uint64_t{0});
    std::printf("\n%s, %zu sources, %llu tokens\n",
                power_law ? "power-law" : "log-normal", lengths.size(),
                static_cast<unsigned long long>(tokens));
    std::puts("   L  method    bins   fill %   pad-only %   plan ms  Msrc/s  Gtok/s  emit ms  emit Gtok/s");

    // Use overlapping views of a bounded data set to exercise tensor writes
    // without requiring storage for hundreds of millions of source tokens.
    constexpr std::size_t pool = 1u << 20;
    std::vector<std::int32_t> ids(pool);
    std::vector<std::uint8_t> masks(pool);
    std::vector<Example> examples;
    for (std::size_t i = 0; i < pool; ++i) {
        ids[i] = static_cast<std::int32_t>(i % 32000);
        masks[i] = static_cast<std::uint8_t>(i % 11 > 4);
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto offset = (i * 7919) % (pool - max_context);
        examples.push_back({std::span(ids).subspan(offset, lengths[i]),
                            std::span(masks).subspan(offset, lengths[i])});
    }

    Packer p;
    Tensors out;
    std::size_t max_segments = 0;
    for (auto size : lengths) max_segments += 1 + (size - 1) / 8192;
    p.reserve(max_segments);
    out.reserve(max_context);
    for (const auto length : {8192u, 16384u, 32768u}) {
        for (auto algorithm : {Algorithm::FirstFitDecreasing, Algorithm::BestFitDecreasing,
                               Algorithm::NextFit}) {
            const Options options{length, algorithm};
            const auto ms = median_ms([&] { p.pack_lengths(lengths, options); });
            std::uint64_t emitted = 0;
            const auto emit_ms = median_ms([&] {
                emitted = 0;
                for (std::size_t b = 0; b < p.bin_count(); ++b) {
                    p.emit_bin(b, examples, out);
                    emitted += static_cast<std::uint32_t>(out.cu_seqlens.back());
                }
            });
            if (emitted != tokens || p.stats().useful_tokens != tokens) {
                throw std::runtime_error("token count mismatch");
            }
            const char* name = algorithm == Algorithm::FirstFitDecreasing ? "FFD" :
                               algorithm == Algorithm::BestFitDecreasing ? "BFD" : "stream";
            const double million_tokens = static_cast<double>(tokens) / 1e6;
            const auto padded_tokens = static_cast<std::uint64_t>(p.segment_count()) * length;
            const double padded_fill = static_cast<double>(tokens) / static_cast<double>(padded_tokens);
            std::printf("%5u  %-6s %7zu %8.3f %12.3f %9.3f %7.3f %7.3f %8.2f %11.3f\n",
                        length, name, p.bin_count(), p.stats().efficiency() * 100.0,
                        padded_fill * 100.0, ms, count / (ms * 1000.0), million_tokens / ms,
                        emit_ms, million_tokens / emit_ms);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main() {
    std::printf("Single thread, seed 20260913, median of %zu after warmup per stage\n", repeats);
    run(false);
    run(true);
}
