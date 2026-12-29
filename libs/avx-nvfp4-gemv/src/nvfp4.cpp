// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(NVFP4_WITH_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace nvfp4 {

float e2m1_to_fp32(std::uint8_t nibble) noexcept {
    return detail::fp4[nibble & 15u];
}

std::uint8_t fp32_to_e2m1(float value) noexcept {
    const float a = std::abs(value);
    // Each midpoint belongs to its even neighbor. NaN maps to signed zero.
    const int magnitude = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f)
                        + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return static_cast<std::uint8_t>(magnitude | (std::signbit(value) ? 8 : 0));
}

float e4m3_to_fp32(std::uint8_t bits) noexcept {
    return detail::fp8[bits];
}

std::uint8_t fp32_to_e4m3(float value) noexcept {
    const auto mag = std::isnan(value) ? 127 : detail::encode_scale(std::abs(value));
    return static_cast<std::uint8_t>(mag | (std::signbit(value) ? 128 : 0));
}

namespace {

#ifdef NVFP4_WITH_AVX2
bool has_avx2_fma() noexcept {
#if defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
    if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include OS support for saving XMM/YMM state in this probe.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

float scalar_amax(std::span<const float> src) noexcept {
    // IEEE magnitude bits sort as unsigned integers, with NaNs above infinity.
    std::uint32_t peak = 0;
    for (float v : src) {
        peak = std::max(peak, std::bit_cast<std::uint32_t>(v) & 0x7fffffffu);
    }
    return std::bit_cast<float>(peak);
}

float tensor_scale(float peak) noexcept {
    if (peak == 0.f) return 1.f;
    // Map the tensor peak to the largest product in the format. Round the
    // quotient only once, including when it enters the FP32 subnormal range.
    float scale = std::max(static_cast<float>(static_cast<double>(peak) / (448.0 * 6.0)),
                           std::numeric_limits<float>::denorm_min());
    // A rounded-up scale must not make the largest reconstructed weight infinite.
    if (static_cast<double>(scale * 448.f) * 6.0 > std::numeric_limits<float>::max()) {
        scale = std::nextafter(scale, 0.f);
    }
    return scale;
}

void scalar_quantize(std::span<const float> src, float global, std::span<BlockNVFP4> dst) noexcept {
    const float six_global = global * 6.f;
    for (auto& b : dst) {
        b.scale_e4m3 = detail::local_scale(scalar_amax(src.first<block_size>()), six_global);
        const float scale = global * detail::fp8[b.scale_e4m3];
        const float divisor = scale == 0.f ? 1.f : scale;
        for (std::size_t i = 0; i < 8; ++i) {
            const auto lo = fp32_to_e2m1(src[2*i] / divisor);
            const auto hi = fp32_to_e2m1(src[2*i + 1] / divisor);
            b.qs[i] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
        src = src.subspan(block_size);
    }
}

void decode(const BlockNVFP4& b, float global, float* dst) noexcept {
    const float scale = global * detail::fp8[b.scale_e4m3];
    for (std::size_t i = 0; i < 8; ++i) {
        dst[2*i]     = scale * detail::fp4[b.qs[i] & 15u];
        dst[2*i + 1] = scale * detail::fp4[b.qs[i] >> 4];
    }
}

void scalar_dequantize(std::span<const BlockNVFP4> src, float global,
                       std::span<float> dst) noexcept {
    for (const auto& b : src) {
        decode(b, global, dst.data());
        dst = dst.subspan(block_size);
    }
}

float scalar_dot(std::span<const BlockNVFP4> row, float global, const float* x) noexcept {
    float sums[block_size]{};
    for (const auto& b : row) {
        float w[block_size];
        decode(b, global, w);
        for (std::size_t j = 0; j < block_size; ++j) {
            sums[j] = std::fma(w[j], x[j], sums[j]);
        }
        x += block_size;
    }
    // Match the reduction tree in the AVX2 kernel.
    for (std::size_t width = 8; width != 0; width /= 2) {
        for (std::size_t j = 0; j < width; ++j) sums[j] += sums[j + width];
    }
    return sums[0];
}

void scalar_gemv(MatrixViewNVFP4 w, const float* x, float* y, std::size_t m) noexcept {
    const auto stride = w.cols / block_size;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto row = w.blocks.subspan(r * stride, stride);
        for (std::size_t i = 0; i < m; ++i) {
            y[i * w.rows + r] = scalar_dot(row, w.global_scale, x + i * w.cols);
        }
    }
}

constexpr detail::Kernels scalar{
    scalar_amax, scalar_quantize, scalar_dequantize, scalar_dot, scalar_gemv
};

const detail::Kernels& kernels(Backend requested) noexcept {
#ifdef NVFP4_WITH_AVX2
    if (resolve_backend(requested) == Backend::AVX2) return detail::avx2;
#else
    (void)requested;
#endif
    return scalar;
}

void check_shape(std::size_t elements, std::size_t blocks) {
    if (elements % block_size || elements / block_size != blocks) {
        throw std::invalid_argument("expected exactly 16 elements per NVFP4 block");
    }
}

void check_scale(float scale) {
    if (!(scale > 0.f && std::isfinite(scale))) {
        throw std::invalid_argument("global scale must be positive and finite");
    }
}

}  // namespace

Backend resolve_backend(Backend requested) noexcept {
#ifdef NVFP4_WITH_AVX2
    static const bool available = has_avx2_fma();
    if (requested != Backend::Scalar && available) return Backend::AVX2;
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

float quantize_fp32_to_nvfp4(std::span<const float> src, std::span<BlockNVFP4> dst,
                             Backend backend) {
    check_shape(src.size(), dst.size());
    const auto& k = kernels(backend);
    const float peak = k.amax(src);
    if (!std::isfinite(peak)) throw std::invalid_argument("NVFP4 input must be finite");
    const float global = tensor_scale(peak);
    k.quantize(src, global, dst);
    return global;
}

void dequantize_nvfp4_to_fp32(std::span<const BlockNVFP4> src, float global_scale,
                              std::span<float> dst, Backend backend) {
    check_shape(dst.size(), src.size());
    check_scale(global_scale);
    kernels(backend).dequantize(src, global_scale, dst);
}

float dot_nvfp4_fp32(std::span<const BlockNVFP4> weights, float global_scale,
                     std::span<const float> x, Backend backend) {
    check_shape(x.size(), weights.size());
    check_scale(global_scale);
    return kernels(backend).dot(weights, global_scale, x.data());
}

void gemv_nvfp4_fp32(MatrixViewNVFP4 w, std::span<const float> x, std::span<float> y,
                     std::size_t m, Backend backend) {
    check_scale(w.global_scale);
    // Validate by division so even hostile dimensions cannot wrap size_t.
    if (m == 0 || m > 16 || w.rows == 0 || w.cols == 0 || w.cols % block_size ||
        w.blocks.size() % w.rows || w.blocks.size() / w.rows != w.cols / block_size ||
        x.size() % m || x.size() / m != w.cols || y.size() % m || y.size() / m != w.rows) {
        throw std::invalid_argument("invalid NVFP4 matrix, batch size or GEMV buffer sizes");
    }
    kernels(backend).gemv(w, x.data(), y.data(), m);
}

}  // namespace nvfp4
