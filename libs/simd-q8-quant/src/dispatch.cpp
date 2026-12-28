// SPDX-License-Identifier: MIT
#include "kernels.h"

#include <algorithm>

#if defined(Q8_HAVE_AVX2)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#    include <immintrin.h>
#  endif
#endif

namespace simd_q8 {
namespace {

#if defined(Q8_HAVE_AVX2)
struct Registers { unsigned a, b, c, d; };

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

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6u) == 6u;
}

Backend detect() noexcept {
    if (cpuid(0).a < 7) return Backend::Scalar;
    // FMA, OSXSAVE, AVX and F16C. Check OSXSAVE before executing XGETBV.
    constexpr unsigned required = (1u << 12) | (7u << 27);
    if ((cpuid(1).c & required) != required || !ymm_enabled()) return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#if defined(Q8_HAVE_VNNI)
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVX_VNNI;
#endif
    return Backend::AVX2;
}
#endif

const detail::Kernels& kernels(Backend requested) noexcept {
    switch (resolve_backend(requested)) {
#if defined(Q8_HAVE_VNNI)
    case Backend::AVX_VNNI: return detail::vnni;
#endif
#if defined(Q8_HAVE_AVX2)
    case Backend::AVX2: return detail::avx2;
#endif
    default: return detail::scalar;
    }
}

template<class B, class T>
void encode(const detail::BlockOps<B>& ops, const T* src, B* dst, std::size_t n) noexcept {
    const auto fn = [&] {
        if constexpr (std::is_same_v<T, float>) return ops.fp32;
        else return ops.bf16;
    }();
    const auto blocks = n / block_size;
    if (blocks) fn(src, dst, blocks);
    if (const auto tail = n % block_size) {
        T padded[block_size]{};
        std::copy_n(src + blocks * block_size, tail, padded);
        fn(padded, dst + blocks, 1);
    }
}

template<class B>
void fuse(const detail::BlockOps<B>& ops, const float* gate, const float* up,
          B* dst, std::size_t n) noexcept {
    const auto blocks = n / block_size;
    if (blocks) ops.fused(gate, up, dst, blocks);
    if (const auto tail = n % block_size) {
        float g[block_size]{}, u[block_size]{};
        std::copy_n(gate + blocks * block_size, tail, g);
        std::copy_n(up + blocks * block_size, tail, u);
        ops.fused(g, u, dst + blocks, 1);
    }
}

template<class B>
void decode(const detail::BlockOps<B>& ops, const B* src, float* dst, std::size_t n) noexcept {
    const auto blocks = n / block_size;
    if (blocks) ops.decode(src, dst, blocks);
    if (const auto tail = n % block_size) {
        float padded[block_size];
        ops.decode(src + blocks, padded, 1);
        std::copy_n(padded, tail, dst + blocks * block_size);
    }
}

}  // namespace

Backend resolve_backend(Backend requested) noexcept {
#if defined(Q8_HAVE_AVX2)
    static const Backend available = detect();
    if (requested == Backend::Scalar) return Backend::Scalar;
    if (requested == Backend::AVX2 && available == Backend::AVX_VNNI) return Backend::AVX2;
    return available;
#else
    (void)requested;
    return Backend::Scalar;
#endif
}

void quantize_fp32_to_q8_1(const float* src, BlockQ8_1* dst, std::size_t n, Backend b) noexcept {
    encode(kernels(b).half, src, dst, n);
}
void quantize_bf16_to_q8_1(const std::uint16_t* src, BlockQ8_1* dst, std::size_t n,
                           Backend b) noexcept {
    encode(kernels(b).half, src, dst, n);
}
void fused_swiglu_fp32_to_q8_1(const float* gate, const float* up, BlockQ8_1* dst,
                               std::size_t n, Backend b) noexcept {
    fuse(kernels(b).half, gate, up, dst, n);
}
void dequantize_q8_1_to_fp32(const BlockQ8_1* src, float* dst, std::size_t n, Backend b) noexcept {
    decode(kernels(b).half, src, dst, n);
}

void quantize_fp32_to_q8_1(const float* src, BlockQ8_1F32* dst, std::size_t n, Backend b) noexcept {
    encode(kernels(b).full, src, dst, n);
}
void quantize_bf16_to_q8_1(const std::uint16_t* src, BlockQ8_1F32* dst, std::size_t n,
                           Backend b) noexcept {
    encode(kernels(b).full, src, dst, n);
}
void fused_swiglu_fp32_to_q8_1(const float* gate, const float* up, BlockQ8_1F32* dst,
                               std::size_t n, Backend b) noexcept {
    fuse(kernels(b).full, gate, up, dst, n);
}
void dequantize_q8_1_to_fp32(const BlockQ8_1F32* src, float* dst, std::size_t n, Backend b) noexcept {
    decode(kernels(b).full, src, dst, n);
}

void swiglu_fp32(const float* gate, const float* up, float* dst, std::size_t n,
                  Backend b) noexcept {
    if (n) kernels(b).activation(gate, up, dst, n);
}

}  // namespace simd_q8
