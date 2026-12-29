// SPDX-License-Identifier: MIT
#include "simd_alibi_pos_bias.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {
using std::size_t;
using pos_bias::Backend;
using Clock = std::chrono::steady_clock;
constexpr size_t heads = 32;
constexpr size_t buckets = 32;

template<class Operation>
double median_us(const std::vector<float>& input, std::vector<float>& scores,
                 Operation run, double& checksum) {
    // More samples for short rows. Resetting the scores is outside the timer.
    const size_t samples = (size_t{1} << 25) / input.size() + 1;
    std::vector<double> times(samples);
    for (size_t i = 0; i < samples + 5; ++i) {
        std::copy(input.begin(), input.end(), scores.begin());
        const auto start = Clock::now();
        run();
        const auto stop = Clock::now();
        checksum += scores[(i * 101) % scores.size()];
        if (i >= 5) times[i - 5] = std::chrono::duration<double, std::micro>(stop - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

double benchmark(size_t length) {
    std::array<float, heads> slopes{};
    pos_bias::alibi_slopes(heads, slopes.data());
    std::array<float, heads * buckets> weights{};
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>(i % 67) / 32.0f - 1;
    std::vector<float> input(heads * length), scores(heads * length);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(i % 503) / 32.0f - 8;

    double checksum = 0;
    for (Backend backend : {Backend::Scalar, Backend::AVX2}) {
        if (backend == Backend::AVX2 && !pos_bias::avx2_available()) continue;
        for (bool t5 : {false, true}) {
            for (float cap : {0.0f, 30.0f}) {
                const auto run = [&] {
                    if (t5)
                        pos_bias::apply_t5_bias_f32(scores.data(), heads, length - 1, length,
                                                    weights.data(), false, buckets, 128, 0, cap, backend);
                    else
                        pos_bias::apply_alibi_causal_f32(scores.data(), heads, length - 1, length,
                                                         slopes.data(), 0, cap, backend);
                };
                const double us = median_us(input, scores, run, checksum);
                const double gb_s = static_cast<double>(2 * sizeof(float) * scores.size()) / (us * 1000.0);
                std::printf("%7zu  %-6s  %-5s  %3.0f  %10.3f  %8.2f\n", length,
                            backend == Backend::Scalar ? "Scalar" : "AVX2",
                            t5 ? "T5" : "ALiBi", static_cast<double>(cap), us, gb_s);
            }
        }
    }
    return checksum;
}
} // namespace

int main() {
    std::printf("32 heads, causal, q_pos = kv_len - 1, median time, score read + write\n");
    std::printf(" kv_len  path    bias   cap     us/call      GB/s\n");
    double checksum = 0;
    for (size_t n : {512u, 4096u, 16384u}) checksum += benchmark(n);
    std::printf("Checksum %.9g\n", checksum);
}
