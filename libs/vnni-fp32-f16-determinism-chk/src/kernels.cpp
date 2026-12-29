#include "internal.hpp"

#include <algorithm>
#include <thread>
#include <type_traits>
#include <vector>

#if PARITY_SIMD
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace parity {
namespace {
struct Features {
    bool avx2{}, fma{}, f16c{}, vnni{};
};

#if PARITY_SIMD
struct Registers { unsigned a, b, c, d; };

Registers cpuid(unsigned leaf, unsigned sub = 0) noexcept {
#ifdef _MSC_VER
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r{};
    __cpuid_count(leaf, sub, r.a, r.b, r.c, r.d);
    return r;
#endif
}

#ifndef _MSC_VER
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6;
}
#endif

Features detect() noexcept {
    Features result;
#if PARITY_SIMD
    if (cpuid(0).a < 7) return result;
    const unsigned flags = cpuid(1).c;
    constexpr unsigned os_avx = (1u << 27) | (1u << 28);
    if ((flags & os_avx) != os_avx || !ymm_enabled()) return result;
    const auto ext = cpuid(7);
    result.avx2 = (ext.b & (1u << 5)) != 0;
    result.fma = (flags & (1u << 12)) != 0;
    result.f16c = (flags & (1u << 29)) != 0;
#if PARITY_VNNI
    result.vnni = ext.a >= 1 && (cpuid(7, 1).a & (1u << 4)) != 0;
#endif
#endif
    return result;
}

template<class Block>
void pack(std::span<const float> input, std::span<Block> output) {
    if (output.size() != blocks_for(input.size()))
        throw std::invalid_argument("incorrect packed row size");
    constexpr int bias = std::is_same_v<Block, ActivationBlock> ? 128 : 0;
    for (auto& block : output) {
        const auto part = input.first(std::min(block_size, input.size()));
        float peak = 0;
        for (float f : part) {
            if (!std::isfinite(f)) throw std::invalid_argument("nonfinite quantization input");
            peak = std::max(peak, std::abs(f));
        }
        block.scale = peak == 0 ? 0 : std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
        block.values.fill(bias);
        if (peak > 0) {
            for (std::size_t i = 0; i < part.size(); ++i) {
                const double q = std::round(static_cast<double>(part[i]) / block.scale);
                using Byte = typename decltype(block.values)::value_type;
                block.values[i] = static_cast<Byte>(static_cast<int>(std::clamp(q, -127., 127.)) + bias);
            }
        }
        input = input.subspan(part.size());
    }
}

template<bool centered>
std::int32_t scalar_i32(const std::int8_t* w, const std::uint8_t* x) noexcept {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < block_size; ++i)
        sum += w[i] * (static_cast<int>(x[i]) - (centered ? 128 : 0));
    return sum;
}

template<class T>
float scalar_dot(std::span<const T> w, std::span<const T> x) noexcept {
    float lanes[8]{};
    const auto end = w.size() - w.size() % 8;
    for (std::size_t i = 0; i < end; ++i)
        lanes[i % 8] = std::fma(detail::decode(w[i]), detail::decode(x[i]), lanes[i % 8]);
    return detail::finish_dot(lanes, w, x, end);
}

template<class W, class X>
detail::DotFn<W, X> select(Backend backend) {
    if constexpr (std::is_same_v<W, WeightBlock>) {
        const auto impl = resolve_backend(Kernel::int8, backend);
#if PARITY_VNNI
        if (impl == Backend::avx_vnni) return detail::vnni_scaled;
#endif
#if PARITY_SIMD
        if (impl == Backend::avx2) return detail::avx2_scaled;
#endif
        (void)impl;
        return detail::scaled_dot<scalar_i32<true>>;
    } else {
        constexpr auto kernel = std::is_same_v<W, float> ? Kernel::fp32 :
                                std::is_same_v<W, Fp16> ? Kernel::fp16 : Kernel::bf16;
        const auto impl = resolve_backend(kernel, backend);
#if PARITY_SIMD
        if (impl == Backend::avx2) return detail::simd_dot;
#endif
        (void)impl;
        return scalar_dot<W>;
    }
}

template<class W, class X>
float checked_dot(std::span<const W> w, std::span<const X> x, Backend backend) {
    if (w.size() != x.size()) throw std::invalid_argument("dot length mismatch");
    return select<W, X>(backend)(w, x);
}

template<class W, class X>
void multiply(std::span<const W> w, std::span<const X> x, std::span<float> y, Execution exec) {
    detail::validate_matrix(w.size(), x.size(), y.size());
    if (!exec.threads) throw std::invalid_argument("zero threads");
    const auto fn = select<W, X>(exec.backend);
    const auto workers = std::min(y.size(), exec.threads);
    if (workers == 0) return;
    const auto run = [=](std::size_t worker) {
        for (std::size_t i = worker; i < y.size(); i += workers)
            y[i] = fn(w.subspan(i * x.size(), x.size()), x);
    };
    if (workers == 1) return run(0);
    std::vector<std::jthread> threads;
    threads.reserve(workers - 1);
    for (std::size_t i = 1; i < workers; ++i) threads.emplace_back(run, i);
    run(0);
}
} // namespace

std::string_view name(Kernel k) noexcept {
    switch (k) {
    case Kernel::fp32: return "fp32";
    case Kernel::fp16: return "fp16";
    case Kernel::bf16: return "bf16";
    case Kernel::int8: return "int8";
    }
    return "unknown";
}

std::string_view name(Backend b) noexcept {
    switch (b) {
    case Backend::automatic: return "auto";
    case Backend::scalar: return "scalar";
    case Backend::avx2: return "avx2";
    case Backend::avx_vnni: return "avx-vnni";
    }
    return "unknown";
}

bool available(Kernel k, Backend b) noexcept {
    static const Features cpu = detect();
    if (static_cast<unsigned>(k) > static_cast<unsigned>(Kernel::int8)) return false;
    switch (b) {
    case Backend::automatic:
    case Backend::scalar: return true;
    case Backend::avx_vnni: return k == Kernel::int8 && cpu.avx2 && cpu.vnni;
    case Backend::avx2:
        return cpu.avx2 && (k == Kernel::int8 || (cpu.fma && (k != Kernel::fp16 || cpu.f16c)));
    }
    return false;
}

Backend resolve_backend(Kernel k, Backend b) {
    if (!available(k, b)) throw std::invalid_argument("unsupported kernel or backend");
    if (b != Backend::automatic) return b;
    if (available(k, Backend::avx_vnni)) return Backend::avx_vnni;
    return available(k, Backend::avx2) ? Backend::avx2 : Backend::scalar;
}

void pack_weights(std::span<const float> in, std::span<WeightBlock> out) { pack(in, out); }
void pack_activations(std::span<const float> in, std::span<ActivationBlock> out) { pack(in, out); }

std::int32_t dot_i32(std::span<const std::int8_t, block_size> w,
                     std::span<const std::uint8_t, block_size> x, Backend backend) {
    const auto impl = resolve_backend(Kernel::int8, backend);
#if PARITY_VNNI
    if (impl == Backend::avx_vnni) return detail::vnni_raw(w.data(), x.data());
#endif
#if PARITY_SIMD
    if (impl == Backend::avx2) return detail::avx2_raw(w.data(), x.data());
#endif
    (void)impl;
    return scalar_i32<false>(w.data(), x.data());
}

float dot(std::span<const float> w, std::span<const float> x, Backend b) {
    return checked_dot(w, x, b);
}
float dot(std::span<const Fp16> w, std::span<const Fp16> x, Backend b) {
    return checked_dot(w, x, b);
}
float dot(std::span<const Bf16> w, std::span<const Bf16> x, Backend b) {
    return checked_dot(w, x, b);
}
float dot(std::span<const WeightBlock> w, std::span<const ActivationBlock> x, Backend b) {
    return checked_dot(w, x, b);
}
void gemv(std::span<const float> w, std::span<const float> x, std::span<float> y, Execution e) {
    multiply(w, x, y, e);
}
void gemv(std::span<const Fp16> w, std::span<const Fp16> x, std::span<float> y, Execution e) {
    multiply(w, x, y, e);
}
void gemv(std::span<const Bf16> w, std::span<const Bf16> x, std::span<float> y, Execution e) {
    multiply(w, x, y, e);
}
void gemv(std::span<const WeightBlock> w, std::span<const ActivationBlock> x,
          std::span<float> y, Execution e) {
    multiply(w, x, y, e);
}
} // namespace parity
