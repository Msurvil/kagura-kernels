// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <limits>
#if defined(K8V4_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace k8v4 {
namespace {

#ifdef K8V4_AVX2
bool detect_avx2_fma() noexcept {
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // The compiler's CPUID builtins also check OS-enabled AVX state.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

const detail::Kernels& kernels(Backend backend) noexcept {
#ifdef K8V4_AVX2
    if (resolve_backend(backend) == Backend::AVX2) return detail::avx2;
#else
    (void)backend;
#endif
    return detail::scalar;
}

bool valid_size(std::size_t floats, std::size_t blocks) noexcept {
    return floats % block_size == 0 && floats / block_size == blocks;
}

}  // namespace

Backend resolve_backend(Backend requested) noexcept {
#ifdef K8V4_AVX2
    if (requested == Backend::Scalar) return Backend::Scalar;
    static const bool available = detect_avx2_fma();
    if (available) return Backend::AVX2;
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

bool pack_k8(std::span<const float> src, std::span<BlockK8> dst, Backend backend) noexcept {
    if (!valid_size(src.size(), dst.size())) return false;
    kernels(backend).pack_k(src.data(), dst.data(), dst.size());
    return true;
}

bool unpack_k8(std::span<const BlockK8> src, std::span<float> dst, Backend backend) noexcept {
    if (!valid_size(dst.size(), src.size())) return false;
    kernels(backend).unpack_k(src.data(), dst.data(), src.size());
    return true;
}

bool pack_v4(std::span<const float> src, std::span<BlockV4> dst, Backend backend) noexcept {
    if (!valid_size(src.size(), dst.size())) return false;
    kernels(backend).pack_v(src.data(), dst.data(), dst.size());
    return true;
}

bool unpack_v4(std::span<const BlockV4> src, std::span<float> dst, Backend backend) noexcept {
    if (!valid_size(dst.size(), src.size())) return false;
    kernels(backend).unpack_v(src.data(), dst.data(), src.size());
    return true;
}

float dot_q_k8(std::span<const float> query, std::span<const BlockK8> key,
               Backend backend) noexcept {
    if (!valid_size(query.size(), key.size())) return std::numeric_limits<float>::quiet_NaN();
    return kernels(backend).dot(query.data(), key.data(), key.size());
}

bool accum_v4(std::span<const BlockV4> value, float weight, std::span<float> out,
              Backend backend) noexcept {
    if (!valid_size(out.size(), value.size())) return false;
    kernels(backend).accum(value.data(), weight, out.data(), value.size());
    return true;
}

bool attention_decode_k8v4(std::span<const float> query, std::span<const BlockK8> keys,
                           std::span<const BlockV4> values, std::span<float> out,
                           Backend backend) noexcept {
    const auto blocks = query.size() / block_size;
    if (blocks == 0 || query.size() % block_size || out.size() != query.size() ||
        keys.size() != values.size() || keys.size() % blocks) return false;
    kernels(backend).decode(query.data(), keys.data(), values.data(), out.data(),
                            blocks, keys.size() / blocks);
    return true;
}

}  // namespace k8v4
