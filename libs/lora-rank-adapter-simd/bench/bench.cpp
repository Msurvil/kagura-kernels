// SPDX-License-Identifier: MIT
#include <lora_rank_adapter_simd/lora.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef LORA_COMPILED_AVX2
void base_avx2(const float*, const float*, float*, std::size_t, std::size_t);
#endif

namespace {
using std::size_t;
using namespace lora;
using Floats = std::vector<float>;

constexpr size_t dim = 4096;
constexpr size_t max_tokens = 8;

Floats random_values(size_t n) {
    static std::uint32_t seed = 517;
    Floats result(n);
    for (float& v : result) {
        seed = seed * 1664525u + 1013904223u;
        v = (static_cast<float>(seed >> 8) * 0x1p-24f - 0.5f) * 0.0625f;
    }
    return result;
}

void base(const float* w, const float* x, float* y, size_t m) {
#ifdef LORA_COMPILED_AVX2
    if (best_backend() == Backend::AVX2) return base_avx2(w, x, y, dim, m);
#endif
    for (size_t t = 0; t < m; ++t) {
        for (size_t row = 0; row < dim; ++row) {
            float dot = 0;
            for (size_t i = 0; i < dim; ++i)
                dot += w[row * dim + i] * x[t * dim + i];
            y[t * dim + row] = dot;
        }
    }
}

template<class Fn>
double median_us(Fn run) {
    using Clock = std::chrono::steady_clock;
    auto measure = [&](unsigned reps) {
        const auto begin = Clock::now();
        for (unsigned i = 0; i < reps; ++i) {
            run();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    };
    run();
    unsigned reps = 1;
    while (reps < 4096 && measure(reps) < 1500) reps *= 2;
    std::array<double, 15> samples{};
    for (auto& sample : samples) sample = measure(reps) / reps;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void check(Status status) {
    if (status != Status::Ok) {
        std::fprintf(stderr, "LoRA call failed (%d)\n", static_cast<int>(status));
        std::exit(1);
    }
}
}  // namespace

int main() {
    const auto w = random_values(dim * dim);
    const auto x = random_values(max_tokens * dim);
    Floats y(x.size()), scratch(max_tokens * 64);
    std::array<size_t, max_tokens + 2> grouping{};
    constexpr std::int32_t routing[]{0, 1, 0, 1, 0, 1, 0, 1};
    std::printf("4096x4096 FP32, %s, median us/batch, overhead = 100 * adapter / base\n",
                best_backend() == Backend::AVX2 ? "AVX2+FMA" : "Scalar");
    std::puts("rank  M     base_us    single_us  single_%     mixed_us   mixed_%");
    double checksum = 0;
    for (const size_t m : std::array<size_t, 3>{1, 4, 8}) {
        const auto base_us = median_us([&] { base(w.data(), x.data(), y.data(), m); });
        checksum += y[m * dim - 1];
        for (const size_t rank : std::array<size_t, 4>{8, 16, 32, 64}) {
            const auto a0 = random_values(rank * dim), b0 = random_values(dim * rank);
            const auto a1 = random_values(rank * dim), b1 = random_values(dim * rank);
            const LoraAdapterView adapters[]{
                {dim, dim, rank, 16, Weights::fp32(a0), Weights::fp32(b0)},
                {dim, dim, rank, 16, Weights::fp32(a1), Weights::fp32(b1)}
            };
            const std::span<const std::int32_t> ids(routing, m);
            const auto single = median_us([&] {
                check(lora_apply_single(adapters[0], m, x, y, scratch));
            });
            checksum += y[m * dim - 1];
            const auto mixed = median_us([&] {
                check(lora_apply_batched_heterogeneous(adapters, ids, x, y, scratch, grouping));
            });
            checksum += y[m * dim - 1];
            std::printf("%4zu %2zu %11.2f %12.2f %9.2f %12.2f %9.2f\n",
                        rank, m, base_us, single, 100 * single / base_us, mixed, 100 * mixed / base_us);
        }
    }
    std::printf("checksum %.6f\n", checksum);
    return std::isfinite(checksum) ? 0 : 1;
}
