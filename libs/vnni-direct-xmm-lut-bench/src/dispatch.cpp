#include "kernels.hpp"

#if defined(XMM_LUT_SIMD)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace xmm_lut {
namespace {

#if defined(XMM_LUT_SIMD)
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

unsigned xcr0_low() noexcept {
#if defined(_MSC_VER)
    return static_cast<unsigned>(_xgetbv(0));
#else
    unsigned low, high;
    __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return low;
#endif
}
#endif

CpuFeatures detect() noexcept {
#if defined(XMM_LUT_SIMD)
    if (cpuid(0).a < 7) return {};
    constexpr unsigned avx_os = (1u << 27) | (1u << 28);
    if ((cpuid(1).c & avx_os) != avx_os || (xcr0_low() & 6) != 6) return {};
    const auto r = cpuid(7);
    if (!(r.b & (1u << 5))) return {};
    const bool vnni = r.a >= 1 && (cpuid(7, 1).a & (1u << 4)) != 0;
    return {true, vnni};
#else
    return {};
#endif
}

} // namespace

CpuFeatures cpu_features() noexcept {
    static const auto features = detect();
    return features;
}

template<std::size_t N>
Status gemv(Shape s, std::span<const PackedBlock<N>> weights,
            std::span<const Q8> activations, std::span<Result> output,
            Options options) noexcept {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (s.tokens == 0 || s.tokens > max_tokens || s.blocks_per_row == 0 ||
        s.blocks_per_row > max_blocks_per_row || s.rows > limit / s.blocks_per_row ||
        s.rows > limit / s.tokens) {
        return Status::invalid_shape;
    }
    if (weights.size() != s.rows * s.blocks_per_row ||
        activations.size() != s.tokens * s.blocks_per_row ||
        output.size() != s.rows * s.tokens) {
        return Status::size_mismatch;
    }

    const detail::Job<N> job{s, weights.data(), activations.data(), output.data(), options.scale};
    if (options.backend == Backend::scalar) {
        if (options.dot != Dot::automatic) return Status::unsupported;
        detail::scalar(job);
        return Status::ok;
    }
    if (options.backend != Backend::gpr && options.backend != Backend::direct_xmm)
        return Status::unsupported;

    const auto cpu = cpu_features();
    auto dot = options.dot;
    if (dot == Dot::automatic) {
        if (!cpu.avx2) {
            detail::scalar(job);
            return Status::ok;
        }
        dot = cpu.avx_vnni ? Dot::avx_vnni : Dot::avx2;
    }
#if defined(XMM_LUT_SIMD)
    if (dot == Dot::avx2 && cpu.avx2) {
        detail::avx2(job, options.backend);
        return Status::ok;
    }
    if (dot == Dot::avx_vnni && cpu.avx_vnni) {
        detail::avx_vnni(job, options.backend);
        return Status::ok;
    }
#endif
    return Status::unsupported;
}

template Status gemv<256>(Shape, std::span<const PackedBlock<256>>, std::span<const Q8>,
                          std::span<Result>, Options) noexcept;
template Status gemv<2048>(Shape, std::span<const PackedBlock<2048>>, std::span<const Q8>,
                           std::span<Result>, Options) noexcept;

} // namespace xmm_lut
