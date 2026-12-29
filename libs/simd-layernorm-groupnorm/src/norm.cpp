// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <limits>

#ifdef SIMD_NORM_HAS_AVX2
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace simd_norm {
namespace {

using namespace detail;

#ifdef SIMD_NORM_HAS_AVX2
struct Features {
    bool avx2_fma;
    bool f16c;
};

#ifndef _MSC_VER
__attribute__((target("xsave")))
#endif
bool os_saves_ymm() noexcept {
    return (_xgetbv(0) & 6u) == 6u;
}

Features detect() noexcept {
    constexpr unsigned required = (1u << 27) | (1u << 28) | (1u << 12); // OSXSAVE, AVX, FMA
    constexpr unsigned f16c = 1u << 29;
    constexpr unsigned avx2 = 1u << 5;
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return {};
    __cpuidex(regs, 1, 0);
    const auto flags = static_cast<unsigned>(regs[2]);
    __cpuidex(regs, 7, 0);
    const auto extended = static_cast<unsigned>(regs[1]);
#else
    unsigned a, b, flags, d, extended, c;
    if (!__get_cpuid(1, &a, &b, &flags, &d) ||
        !__get_cpuid_count(7, 0, &a, &extended, &c, &d)) return {};
#endif
    return {(flags & required) == required && (extended & avx2) && os_saves_ymm(),
            (flags & f16c) != 0};
}
#endif

struct Scalar {
    template<Element T>
    static Stats reduce(const T* x, T* residual, Region region, float eps) noexcept {
        // Welford's recurrence, with a double-precision mean and centered sum.
        double mean = 0, m2 = 0, count = 0;
        for (size_t row = 0; row < region.count; ++row) {
            for (size_t i = 0; i < region.width; ++i) {
                const size_t k = row * region.stride + i;
                float v = static_cast<float>(x[k]);
                if (residual) {
                    residual[k] = static_cast<T>(static_cast<float>(residual[k]) + v);
                    v = static_cast<float>(residual[k]);
                }
                const double delta = v - mean;
                mean += delta / ++count;
                m2 += delta * (v - mean);
            }
        }
        return finish(mean, m2, count, eps);
    }

    template<bool Broadcast, Element T>
    static void apply(const T* x, T* y, size_t width, Stats stats, const float* weight,
                      const float* bias, bool silu) noexcept {
        for (size_t i = 0; i < width; ++i) {
            scalar_output<Broadcast>(x, y, i, stats, weight, bias, silu);
        }
    }
};

template<Element T>
Status dispatch(const Job<T>& job) noexcept {
    const auto& opt = job.options;
    constexpr size_t max_count = std::numeric_limits<size_t>::max() / sizeof(T);
    if (!job.x || !job.y || job.y == job.residual ||
        !job.n || !job.c || !job.l || !job.groups || job.c % job.groups ||
        job.n > max_count / job.c / job.l ||
        (job.layout != Layout::NCL && job.layout != Layout::NLC) ||
        !std::isfinite(opt.eps) || opt.eps < 0) {
        return Status::InvalidArgument;
    }
    const Backend backend = opt.backend == Backend::Auto ? best_backend<T>() : opt.backend;
    if (backend == Backend::Scalar) {
        run<Scalar>(job);
        return Status::Ok;
    }
    if (backend != Backend::AVX2) return Status::InvalidArgument;
#ifdef SIMD_NORM_HAS_AVX2
    if (best_backend<T>() == Backend::AVX2) {
        run_avx2(job);
        return Status::Ok;
    }
#endif
    return Status::UnsupportedBackend;
}

} // namespace

template<Element T>
Backend best_backend() noexcept {
#ifdef SIMD_NORM_HAS_AVX2
    static const Features cpu = detect();
    if (cpu.avx2_fma && (!std::same_as<T, fp16> || cpu.f16c)) return Backend::AVX2;
#endif
    return Backend::Scalar;
}

template<Element T>
Status layernorm(const T* x, T* y, std::size_t rows, std::size_t width, Options opt) noexcept {
    return dispatch(detail::Job<T>{x, nullptr, y, rows, width, 1, 1, Layout::NLC, false, opt});
}

template<Element T>
Status residual_add_layernorm(const T* x, T* residual, T* y, std::size_t rows,
                              std::size_t width, Options opt) noexcept {
    if (!residual) return Status::InvalidArgument;
    return dispatch(detail::Job<T>{x, residual, y, rows, width, 1, 1, Layout::NLC, false, opt});
}

template<Element T>
Status groupnorm(const T* x, T* y, std::size_t n, std::size_t c, std::size_t l,
                 std::size_t groups, Layout layout, bool silu, Options opt) noexcept {
    return dispatch(detail::Job<T>{x, nullptr, y, n, c, l, groups, layout, silu, opt});
}

#define INSTANTIATE(T) \
    template Backend best_backend<T>() noexcept; \
    template Status layernorm<T>(const T*, T*, std::size_t, std::size_t, Options) noexcept; \
    template Status residual_add_layernorm<T>(const T*, T*, T*, std::size_t, std::size_t, Options) noexcept; \
    template Status groupnorm<T>(const T*, T*, std::size_t, std::size_t, std::size_t, std::size_t, Layout, bool, Options) noexcept

INSTANTIATE(float);
INSTANTIATE(fp16);
INSTANTIATE(bf16);
#undef INSTANTIATE

} // namespace simd_norm
