#include "moe_quant/dispatcher.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace {
namespace mq = moe_quant;
using Clock = std::chrono::steady_clock;
constexpr std::size_t hidden = 5120;
constexpr std::size_t samples = 9;
constexpr std::size_t warmup = 24;

template<class T>
std::vector<T> make_input(std::size_t elements) {
    std::vector<T> input(elements);
    std::uint32_t state = 0x351cd29U;
    for (auto& x : input) {
        state = state * 1664525U + 1013904223U;
        const float value = (static_cast<int>(state >> 8) - 8388608) / 1048576.0f;
        if constexpr (std::is_same_v<T, float>) {
            x = value;
        } else {
            x = mq::BFloat16::from_float(value);
        }
    }
    return input;
}

template<class T>
void sweep(const char* type) {
    for (std::size_t m : {1, 4, 5, 8, 32}) {
        const auto input = ::make_input<T>(m * hidden);
        const auto repetitions = std::max<std::size_t>(64, (1U << 22) / input.size());
        double baseline = 0;
        for (std::size_t threads = 1; threads <= 8; ++threads) {
            mq::ParallelQuantDispatcher pool(threads);
            for (std::size_t i = 0; i < warmup; ++i) (void)pool.quantize(input, m, hidden);

            std::array<double, samples> times{};
            for (auto& elapsed : times) {
                const auto start = Clock::now();
                for (std::size_t i = 0; i < repetitions; ++i) {
                    (void)pool.quantize(input, m, hidden);
                }
                const auto end = Clock::now();
                elapsed = std::chrono::duration<double, std::micro>(end - start).count()
                          / static_cast<double>(repetitions);
            }
            const auto stats = pool.stats();
            if (stats.quantized_batches != warmup + samples * repetitions || stats.cache_hits != 0) {
                std::abort();
            }
            std::sort(times.begin(), times.end());
            const double us = times[samples / 2];
            if (threads == 1) baseline = us;
            const double bandwidth = static_cast<double>(input.size() * sizeof(T)) / (us * 1000.0);
            std::printf("%s,%zu,%zu,%zu,%zu,%.3f,%.3f,%.3f\n", type, m, hidden, threads,
                        stats.last_workers, us, bandwidth, baseline / us);
        }
    }
}
} // namespace

int main() {
    std::fprintf(stderr, "backend=%s, median of %zu samples, input bytes only\n",
                 moe_quant::avx2_fma_available() ? "AVX2/FMA" : "scalar", samples);
    std::puts("dtype,M,H,threads,active,us/batch,GB/s,speedup");
    ::sweep<moe_quant::BFloat16>("BF16");
    ::sweep<float>("FP32");
}
