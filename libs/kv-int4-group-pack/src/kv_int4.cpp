// SPDX-License-Identifier: MIT
#include "detail.hpp"

#if defined(KV_INT4_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace kv_int4 {
namespace {

#ifdef KV_INT4_HAS_AVX2
bool supports_avx2_fma() noexcept {
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // The compiler runtime checks CPUID and OS support for saving XMM/YMM.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

const detail::BackendKernels& kernels(Backend backend) noexcept {
#ifdef KV_INT4_HAS_AVX2
    if (resolve_backend(backend) == Backend::AVX2) return detail::avx2;
#else
    (void)backend;
#endif
    return detail::scalar;
}

constexpr std::size_t blocks(std::size_t dim) noexcept {
    return dim % group_size == 0 ? dim / group_size : 0;
}

}  // namespace

Backend resolve_backend(Backend requested) noexcept {
#ifdef KV_INT4_HAS_AVX2
    if (requested == Backend::Scalar) return Backend::Scalar;
    static const bool available = supports_avx2_fma();
    if (available) return Backend::AVX2;
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

void pack_fp32_to_kv_q4_asym(const float* src, BlockKVQ4Asym* dst, std::size_t dim,
                             Backend backend) noexcept {
    kernels(backend).asym.pack(src, dst, blocks(dim));
}

void pack_fp32_to_kv_q4_sym(const float* src, BlockKVQ4Sym* dst, std::size_t dim,
                            Backend backend) noexcept {
    kernels(backend).sym.pack(src, dst, blocks(dim));
}

void unpack_kv_q4_asym_to_fp32(const BlockKVQ4Asym* src, float* dst, std::size_t dim,
                               Backend backend) noexcept {
    kernels(backend).asym.unpack(src, dst, blocks(dim));
}

void unpack_kv_q4_sym_to_fp32(const BlockKVQ4Sym* src, float* dst, std::size_t dim,
                              Backend backend) noexcept {
    kernels(backend).sym.unpack(src, dst, blocks(dim));
}

float dot_fp32_kv_q4_asym(const float* query, const BlockKVQ4Asym* keys,
                          std::size_t dim, Backend backend) noexcept {
    return kernels(backend).asym.dot(query, keys, blocks(dim));
}

float dot_fp32_kv_q4_sym(const float* query, const BlockKVQ4Sym* keys,
                         std::size_t dim, Backend backend) noexcept {
    return kernels(backend).sym.dot(query, keys, blocks(dim));
}

void weighted_accum_kv_q4(float* out, float weight, const BlockKVQ4Asym* values,
                          std::size_t dim, Backend backend) noexcept {
    kernels(backend).asym.accum(out, weight, values, blocks(dim));
}

void weighted_accum_kv_q4(float* out, float weight, const BlockKVQ4Sym* values,
                          std::size_t dim, Backend backend) noexcept {
    kernels(backend).sym.accum(out, weight, values, blocks(dim));
}

}  // namespace kv_int4
