// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <stdexcept>

#if defined(MXFP4_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mxfp4 {
namespace {

#ifdef MXFP4_HAS_AVX2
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
    // The compiler's CPUID probe also checks OS support for YMM state.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

const detail::Kernels& select(Backend backend) {
    if (backend == Backend::Auto) backend = best_backend();
    if (backend == Backend::Scalar) return detail::scalar;
#ifdef MXFP4_HAS_AVX2
    if (backend == Backend::AVX2 && backend_available(backend)) return detail::avx2;
#endif
    throw std::invalid_argument("MXFP4 backend unavailable");
}

bool has_shape(std::size_t size, std::size_t rows, std::size_t cols) noexcept {
    return rows == 0 ? size == 0 : size / rows == cols && size % rows == 0;
}

void check_blocks(std::size_t blocks, std::size_t elements) {
    if (!has_shape(elements, block_size, blocks))
        throw std::invalid_argument("expected exactly 32 elements per block");
}

}  // namespace

Backend best_backend() noexcept {
#ifdef MXFP4_HAS_AVX2
    static const Backend best = supports_avx2_fma() ? Backend::AVX2 : Backend::Scalar;
    return best;
#else
    return Backend::Scalar;
#endif
}

bool backend_available(Backend backend) noexcept {
    return backend == Backend::Auto || backend == Backend::Scalar || backend == best_backend();
}

void quantize_fp32_to_mxfp4(std::span<const float> src, std::span<BlockMXFP4> dst,
                            Backend backend) {
    check_blocks(dst.size(), src.size());
    select(backend).pack(src.data(), dst.data(), dst.size());
}

void dequantize_mxfp4_to_fp32(std::span<const BlockMXFP4> src, std::span<float> dst,
                              Backend backend) {
    check_blocks(src.size(), dst.size());
    select(backend).unpack(src.data(), dst.data(), src.size());
}

float dot_mxfp4_fp32(std::span<const BlockMXFP4> weights, std::span<const float> x,
                     Backend backend) {
    check_blocks(weights.size(), x.size());
    float result = 0;
    const auto& impl = select(backend);
    if (!weights.empty()) impl.gemv(weights.data(), x.data(), &result, 1, weights.size(), 1);
    return result;
}

void gemv_mxfp4_fp32(MatrixViewMXFP4 weights, std::span<const float> x, std::span<float> y,
                      std::size_t m, Backend backend) {
    const auto [blocks, rows, cols] = weights;
    const auto stride = cols / block_size;
    if (m < 1 || m > 16 || cols % block_size != 0 ||
        !has_shape(blocks.size(), rows, stride) || !has_shape(x.size(), m, cols) ||
        !has_shape(y.size(), m, rows))
        throw std::invalid_argument("invalid MXFP4 matrix or batch dimensions");

    const auto& impl = select(backend);
    if (cols == 0) std::fill(y.begin(), y.end(), 0.f);
    else if (rows != 0) impl.gemv(blocks.data(), x.data(), y.data(), rows, stride, m);
}

}  // namespace mxfp4
