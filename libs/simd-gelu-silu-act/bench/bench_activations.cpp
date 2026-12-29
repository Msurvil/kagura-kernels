#include "simd_act.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>

#ifdef SIMD_ACT_HAS_AVX2
template<simd_act::Element T>
void multiply_avx2(const T*, const T*, T*, std::size_t);
#endif

namespace {
using namespace simd_act;

template<Element T>
void multiply(const T* x, const T* up, T* out, std::size_t n, Backend backend) {
#ifdef SIMD_ACT_HAS_AVX2
    if (backend == Backend::AVX2) return multiply_avx2(x, up, out, n);
#else
    (void)backend;
#endif
    for (std::size_t i = 0; i < n; ++i)
        out[i] = T(static_cast<float>(x[i]) * static_cast<float>(up[i]));
}

template<class Call>
double median_us(Call call) {
    using Clock = std::chrono::steady_clock;
    using Micros = std::chrono::duration<double, std::micro>;
    auto run = [&](int repeats) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) {
            call();
            std::atomic_signal_fence(std::memory_order_acq_rel);
        }
        return Micros(Clock::now() - start).count();
    };
    call(); // warm the data and initialize dispatch
    int repeats = 1;
    while (run(repeats) < 1000) repeats *= 2;
    std::array<double, 7> times{};
    for (auto& t : times) t = run(repeats) / repeats;
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

template<Element T>
void benchmark(std::size_t n, Backend backend) {
    std::vector<T> gate(n), up(n), out(n), tmp(n), pairs(2 * n);
    std::uint32_t state = 42;
    auto random = [&] {
        state = 1664525u * state + 1013904223u;
        return static_cast<float>(state >> 8) * 0x1p-23f - 1;
    };
    for (std::size_t i = 0; i < n; ++i) {
        pairs[2 * i] = gate[i] = T(6 * random());
        pairs[2 * i + 1] = up[i] = T(2 * random());
    }
    auto measure = [&](const char* name, const char* mode, int streams, auto call) {
        const double us = median_us(call);
        const double gbps = static_cast<double>(n * sizeof(T)) * streams / (1000 * us);
        std::printf("%s,%s,%zu,%s,%s,%.4f,%.3f\n",
                    std::same_as<T, float> ? "FP32" : "BF16",
                    backend == Backend::Scalar ? "Scalar" : "AVX2", n, name, mode, us, gbps);
    };
    using Unary = void (*)(const T*, T*, std::size_t, Backend);
    using Split = void (*)(const T*, const T*, T*, std::size_t, Backend);
    auto unary = [&](const char* name, Unary fn) {
        measure(name, "unary", 2, [&] { fn(gate.data(), out.data(), n, backend); });
    };
    auto gated = [&](const char* name, Unary fn, Split fused, Unary interleaved) {
        measure(name, "unfused", 5, [&] {
            fn(gate.data(), tmp.data(), n, backend);
            multiply(tmp.data(), up.data(), out.data(), n, backend);
        });
        measure(name, "fused", 3, [&] {
            fused(gate.data(), up.data(), out.data(), n, backend);
        });
        measure(name, "interleaved", 3, [&] {
            interleaved(pairs.data(), out.data(), n, backend);
        });
    };
    unary("silu", silu);
    unary("gelu_erf", gelu_erf);
    unary("gelu_tanh", gelu_tanh);
    unary("quick_gelu", quick_gelu);
    unary("relu_squared", relu_squared);
    gated("swiglu", silu, swiglu, swiglu_interleaved);
    gated("geglu_erf", gelu_erf, geglu_erf, geglu_erf_interleaved);
    gated("geglu_tanh", gelu_tanh, geglu_tanh, geglu_tanh_interleaved);
}
} // namespace

int main() {
    std::puts("dtype,backend,n,activation,mode,us,GB/s");
    constexpr std::size_t sizes[]{2048, 8192, 32768, 262144};
    for (auto backend : {Backend::Scalar, Backend::AVX2}) {
        if (!available(backend)) continue;
        for (auto n : sizes) {
            benchmark<float>(n, backend);
            benchmark<bf16>(n, backend);
        }
    }
}
