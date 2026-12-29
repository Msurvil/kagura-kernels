#include "draft_mla/attention.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace dm = draft_mla;

namespace {

constexpr std::size_t heads = 16, kv_heads = 4, dim = 128;
constexpr std::size_t samples = 9;
using Tensor = std::array<float, heads * dim>;

// Single-query scalar FP32 baseline. The benchmark translation unit is built
// with auto-vectorization off. Both kernels use the same wrapped FP32 cache.
void scalar(const dm::Config& config, const Tensor& q, dm::KVCache<float> kv,
            Tensor& output, float* scores) {
    const auto scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
    for (std::size_t h = 0; h < heads; ++h) {
        const auto group_start = (h / (heads / kv_heads)) * config.capacity;
        auto slot = config.first;
        float peak = -std::numeric_limits<float>::infinity();
        for (std::size_t t = 0; t < config.window; ++t) {
            const auto key = kv.keys.data() + (group_start + slot) * dim;
            float dot = 0.0f;
            for (std::size_t j = 0; j < dim; ++j) {
                dot += q[h * dim + j] * key[j];
            }
            scores[t] = dot * scale;
            peak = std::max(peak, scores[t]);
            if (++slot == config.capacity) {
                slot = 0;
            }
        }
        float sum = 0.0f;
        for (std::size_t t = 0; t < config.window; ++t) {
            scores[t] = std::exp(scores[t] - peak);
            sum += scores[t];
        }
        const float inverse = 1.0f / sum;
        float* result = output.data() + h * dim;
        std::fill_n(result, dim, 0.0f);
        slot = config.first;
        for (std::size_t t = 0; t < config.window; ++t) {
            const auto value = kv.values.data() + (group_start + slot) * dim;
            const auto probability = scores[t] * inverse;
            for (std::size_t j = 0; j < dim; ++j) {
                result[j] += probability * value[j];
            }
            if (++slot == config.capacity) {
                slot = 0;
            }
        }
    }
}

void require(bool passed) {
    if (!passed) {
        std::fputs("Benchmark correctness check failed\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

template<class Kernel>
double measure(Kernel kernel, const Tensor& output, std::size_t iterations) {
    using Clock = std::chrono::steady_clock;
    double checksum = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        kernel();
        checksum += output[(137 * i) % output.size()];
    }
    const auto end = Clock::now();
    require(std::isfinite(checksum));
    return std::chrono::duration<double, std::micro>(end - start).count() /
           static_cast<double>(iterations);
}

void benchmark(std::size_t window) {
    const dm::Config config{window, window, window / 3, 1, heads, kv_heads, dim};
    Tensor q{}, plain{}, fast{};
    std::vector<float> keys(kv_heads * window * dim), values(keys.size());
    std::uint32_t state = 0x76f32bU;
    const auto fill = [&](auto& data) {
        for (auto& x : data) {
            state = state * 1664525U + 1013904223U;
            x = static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
        }
    };
    fill(q);
    fill(keys);
    fill(values);

    const dm::KVCache<float> kv{keys, values};
    alignas(dm::scratch_alignment) std::array<float, 2 * dm::max_window> scratch{};
    const auto run_scalar = [&] { scalar(config, q, kv, plain, scratch.data()); };
    const auto run_avx = [&] {
        require(dm::attention_forward(config, q, kv, fast, scratch) == dm::Status::ok);
    };
    std::array<double, heads * dim> gold{};
    require(dm::attention_reference(config, q, kv, gold) == dm::Status::ok);
    for (int i = 0; i < 10; ++i) {
        run_scalar();
        run_avx();
    }
    for (std::size_t i = 0; i < gold.size(); ++i) {
        require(std::abs(plain[i] - gold[i]) <= 1e-5 && std::abs(fast[i] - gold[i]) <= 1e-5);
    }

    const auto iterations = 131072 / window;
    std::array<double, samples> baseline{}, avx{};
    for (std::size_t i = 0; i < samples; ++i) {
        if (i % 2 == 0) {
            baseline[i] = measure(run_scalar, plain, iterations);
            avx[i] = measure(run_avx, fast, iterations);
        } else {
            avx[i] = measure(run_avx, fast, iterations);
            baseline[i] = measure(run_scalar, plain, iterations);
        }
    }
    std::sort(baseline.begin(), baseline.end());
    std::sort(avx.begin(), avx.end());
    const double plain_us = baseline[samples / 2];
    const double avx_us = avx[samples / 2];
    const double kflops = static_cast<double>(4 * window * heads * dim) / 1000.0;
    std::printf("%3zu  %14.3f  %14.2f  %13.3f  %12.2f  %7.2fx\n",
                window, plain_us, kflops / plain_us, avx_us, kflops / avx_us, plain_us / avx_us);
}

} // namespace

int main() {
    std::puts("FP32, H_q=16, H_kv=4, D=128, wrapped, one query, median of 9 batches");
    std::puts("  W  scalar us/tok  scalar GFLOP/s    AVX2 us/tok  AVX2 GFLOP/s   speedup");
    for (auto window : {64U, 128U, 256U, 384U}) {
        benchmark(window);
    }
}
