// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>
#include <numbers>

#if defined(SRR_HAVE_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace simd_rmsnorm_rope {

fp16::fp16(float value) noexcept : bits(detail::pack_half(value)) {}
fp16::operator float() const noexcept { return detail::unpack_half(bits); }
bf16::bf16(float value) noexcept : bits(detail::pack_bfloat(value)) {}
bf16::operator float() const noexcept { return detail::unpack_bfloat(bits); }

namespace {

#if defined(SRR_HAVE_AVX2)
struct CpuFeatures {
    bool avx2_fma;
    bool f16c;
};

CpuFeatures detect_cpu() noexcept {
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return {};
    __cpuidex(regs, 1, 0);
    const auto features = static_cast<unsigned>(regs[2]);
    if ((features & required) != required || (_xgetbv(0) & 6) != 6) return {};
    __cpuidex(regs, 7, 0);
    const auto extended = static_cast<unsigned>(regs[1]);
#else
    unsigned a, b, features, d;
    if (!__get_cpuid(1, &a, &b, &features, &d) || (features & required) != required) return {};
    // XCR0 must enable both XMM and YMM state. Keep this TU baseline-safe.
    unsigned xcr0;
    __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(d) : "c"(0));
    unsigned c;
    if ((xcr0 & 6) != 6 || !__get_cpuid_count(7, 0, &a, &b, &c, &d)) return {};
    const auto extended = b;
#endif
    return {(extended & (1u << 5)) != 0, (features & (1u << 29)) != 0};
}

const CpuFeatures& cpu() noexcept {
    static const auto features = detect_cpu();
    return features;
}
#endif

template<Element T>
const detail::Kernels<T>* select(Backend requested) noexcept {
    if (requested == Backend::Auto) requested = best_backend<T>();
    if (requested == Backend::Scalar) {
        static constexpr detail::Kernels<T> scalar{detail::norm_kernel<detail::Scalar, T>,
                                                   detail::rope_kernel<detail::Scalar, T>};
        return &scalar;
    }
#if defined(SRR_HAVE_AVX2)
    if (requested == Backend::AVX2 && best_backend<T>() == Backend::AVX2)
        return &detail::avx2_kernels<T>();
#endif
    return nullptr;
}

template<class T>
constexpr bool fits(std::size_t rows, std::size_t cols) noexcept {
    constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    return cols != 0 && rows != 0 && rows <= max_bytes / sizeof(T) / cols;
}

bool positive_finite(float value) noexcept {
    return value > 0.0f && std::isfinite(value);
}

template<Element T>
Status norm_impl(const T* x, T* residual, const T* weight, T* y, std::size_t rows,
                 std::size_t n, float eps, Backend backend) noexcept {
    if (!x || !y || !weight || !fits<T>(rows, n) || !positive_finite(eps) ||
        y == weight || residual == weight || residual == x || residual == y)
        return Status::InvalidArgument;
    const auto* kernels = select<T>(backend);
    if (!kernels) return Status::UnsupportedBackend;
    kernels->norm(x, residual, weight, y, rows, n, eps);
    return Status::Ok;
}

template<Element T>
Status rope_impl(const T* x, const T* weight, T* y, Shape shape, const std::int32_t* positions,
                 RopeTables tables, Layout layout, float eps, Backend backend) noexcept {
    const auto [tokens, heads, n] = shape;
    const auto dim = tables.rotary_dim;
    if (!x || !y || y == weight || !fits<T>(tokens, heads) || !fits<T>(tokens * heads, n) ||
        dim > n || dim % 2 != 0 || (layout != Layout::GPTJ && layout != Layout::NeoX))
        return Status::InvalidArgument;
    const auto* kernels = select<T>(backend);
    if (!kernels) return Status::UnsupportedBackend;
    if (dim == 0) {
        if (weight) kernels->norm(x, nullptr, weight, y, tokens * heads, n, eps);
        else if (x != y) std::memcpy(y, x, tokens * heads * n * sizeof(T));
        return Status::Ok;
    }
    if (!tables.cos || !tables.sin || !positions || !fits<float>(tables.n_positions, dim / 2))
        return Status::InvalidArgument;
    // Check every position before touching output, including for in-place calls.
    for (std::size_t t = 0; t < tokens; ++t)
        if (positions[t] < 0 || static_cast<std::size_t>(positions[t]) >= tables.n_positions)
            return Status::InvalidArgument;
    kernels->rope(x, weight, y, shape, positions, tables, layout, eps);
    return Status::Ok;
}

} // namespace

template<Element T>
Backend best_backend() noexcept {
#if defined(SRR_HAVE_AVX2)
    if (cpu().avx2_fma && (!std::same_as<T, fp16> || cpu().f16c)) return Backend::AVX2;
#endif
    return Backend::Scalar;
}

template<Element T>
Status rmsnorm(const T* x, const T* weight, T* y, std::size_t rows, std::size_t hidden_dim,
               float eps, Backend backend) noexcept {
    return norm_impl<T>(x, nullptr, weight, y, rows, hidden_dim, eps, backend);
}

template<Element T>
Status rmsnorm_residual(const T* x, T* residual, const T* weight, T* y, std::size_t rows,
                        std::size_t hidden_dim, float eps, Backend backend) noexcept {
    if (!residual) return Status::InvalidArgument;
    return norm_impl(x, residual, weight, y, rows, hidden_dim, eps, backend);
}

Status rope_precompute_tables(float* cos, float* sin, std::size_t n_positions,
                              std::size_t rotary_dim, RopeConfig config) noexcept {
    const auto pairs = rotary_dim / 2;
    if (!cos || !sin || cos == sin || rotary_dim % 2 != 0 || !fits<float>(n_positions, pairs) ||
        !(config.theta_base > 1.0) || !std::isfinite(config.theta_base))
        return Status::InvalidArgument;

    const bool yarn = config.scaling == Scaling::YaRN;
    const bool ntk = config.scaling == Scaling::NTK;
    if (!ntk && !yarn && config.scaling != Scaling::Standard) return Status::InvalidArgument;
    if ((yarn || ntk) && (!(config.scale_factor >= 1.0) || !std::isfinite(config.scale_factor)))
        return Status::InvalidArgument;

    const auto count = static_cast<double>(pairs);
    const double log_base = std::log(config.theta_base);
    double low = 0.0, high = 1.0;
    if (yarn) {
        if (config.original_context_length == 0 || !std::isfinite(config.beta_fast) ||
            !(config.beta_fast > config.beta_slow && config.beta_slow > 0.0) ||
            !positive_finite(config.mscale)) return Status::InvalidArgument;
        const double turns = static_cast<double>(config.original_context_length) /
                             (2.0 * std::numbers::pi);
        const auto boundary = [=](double beta) {
            return count * (std::log(turns) - std::log(beta)) / log_base;
        };
        low = std::floor(boundary(config.beta_fast));
        high = std::ceil(boundary(config.beta_slow));
    }

    // Static NTK scaling changes the base by factor^(d/(d-2)).
    // For one pair, its sole frequency is always 1.
    double step = log_base / count;
    if (ntk && pairs > 1) step += std::log(config.scale_factor) / (count - 1.0);
    const double amplitude = yarn ? config.mscale : 1.0;
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto index = static_cast<double>(i);
        double freq = std::exp(-index * step);
        if (yarn) {
            const double ramp = std::clamp((index - low) / std::max(1.0, high - low), 0.0, 1.0);
            freq *= (1.0 - ramp) + ramp / config.scale_factor;
        }
        for (std::size_t p = 0; p < n_positions; ++p) {
            const double angle = static_cast<double>(p) * freq;
            cos[p * pairs + i] = static_cast<float>(amplitude * std::cos(angle));
            sin[p * pairs + i] = static_cast<float>(amplitude * std::sin(angle));
        }
    }
    return Status::Ok;
}

template<Element T>
Status rope_apply(const T* x, T* y, Shape shape, const std::int32_t* positions, RopeTables tables,
                  Layout layout, Backend backend) noexcept {
    return rope_impl<T>(x, nullptr, y, shape, positions, tables, layout, 0.0f, backend);
}

template<Element T>
Status rmsnorm_rope_fused(const T* x, const T* weight, T* y, Shape shape,
                          const std::int32_t* positions, RopeTables tables, Layout layout,
                          float eps, Backend backend) noexcept {
    if (!weight || !positive_finite(eps)) return Status::InvalidArgument;
    return rope_impl(x, weight, y, shape, positions, tables, layout, eps, backend);
}

#define SRR_INSTANTIATE(T) \
    template Backend best_backend<T>() noexcept; \
    template Status rmsnorm<T>(const T*, const T*, T*, std::size_t, std::size_t, float, Backend) noexcept; \
    template Status rmsnorm_residual<T>(const T*, T*, const T*, T*, std::size_t, std::size_t, float, Backend) noexcept; \
    template Status rope_apply<T>(const T*, T*, Shape, const std::int32_t*, RopeTables, Layout, Backend) noexcept; \
    template Status rmsnorm_rope_fused<T>(const T*, const T*, T*, Shape, const std::int32_t*, RopeTables, Layout, float, Backend) noexcept

SRR_INSTANTIATE(float);
SRR_INSTANTIATE(fp16);
SRR_INSTANTIATE(bf16);
#undef SRR_INSTANTIATE

} // namespace simd_rmsnorm_rope
