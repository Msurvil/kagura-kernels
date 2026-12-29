// SPDX-License-Identifier: MIT
#include "detail.h"

#if Q8K_AVX2
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace q8k {
namespace {

#if Q8K_AVX2
struct Registers {
    unsigned eax, ebx, ecx, edx;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

#if !defined(_MSC_VER) || defined(__clang__)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6u) == 6u;
}
#endif

Backend detect() noexcept {
#if Q8K_AVX2
    if (cpuid(0).eax < 7) return Backend::Scalar;
    constexpr unsigned avx_osxsave = (1u << 28) | (1u << 27);
    if ((cpuid(1).ecx & avx_osxsave) != avx_osxsave || !ymm_enabled())
        return Backend::Scalar;
    const Registers features = cpuid(7);
    if (!(features.ebx & (1u << 5))) return Backend::Scalar;
#if Q8K_VNNI
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return Backend::AVXVNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

const detail::Kernels& select(Backend requested) noexcept {
    if (requested == Backend::Scalar) return detail::scalar;
#if Q8K_AVX2
    const Backend best = best_backend();
#if Q8K_VNNI
    if (best == Backend::AVXVNNI && requested != Backend::AVX2) return detail::vnni;
#endif
    if (best != Backend::Scalar) return detail::avx2;
#endif
    return detail::scalar;
}

bool fits(std::size_t rows, std::size_t width, std::size_t stride,
          std::size_t element_size) noexcept {
    const auto capacity = std::numeric_limits<std::size_t>::max() / element_size;
    return rows && width && stride >= width && width <= capacity &&
           rows - 1 <= (capacity - width) / stride;
}

bool valid(MatrixViewQ8K v) noexcept {
    const auto blocks = v.cols / QK_K;
    return v.data && v.cols % QK_K == 0 &&
           fits(v.rows, blocks, v.stride_blocks ? v.stride_blocks : blocks, sizeof(BlockQ8K));
}

} // namespace

Backend best_backend() noexcept {
    static const Backend best = detect();
    return best;
}

bool is_supported(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto:
    case Backend::Scalar: return true;
    case Backend::AVX2: return best_backend() != Backend::Scalar;
    case Backend::AVXVNNI: return best_backend() == Backend::AVXVNNI;
    }
    return false;
}

void quantize_q8k(const float* src, BlockQ8K* dst, std::size_t blocks, Backend backend) noexcept {
    select(backend).quantize(src, dst, blocks);
}

void dequantize_q8k(const BlockQ8K* src, float* dst, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks; ++i)
        for (std::size_t j = 0; j < QK_K; ++j)
            dst[i * QK_K + j] = src[i].d * static_cast<float>(src[i].qs[j]);
}

std::int32_t dot_q8k_q8k_integer(const BlockQ8K& a, const BlockQ8K& b, Backend backend) noexcept {
    return select(backend).integer(a, b);
}

float dot_q8k_q8k(const BlockQ8K* a, const BlockQ8K* b, std::size_t blocks,
                  Backend backend) noexcept {
    return select(backend).dot(a, b, blocks);
}

bool gemm_q8k_f32(MatrixViewQ8K weights, MatrixViewQ8K inputs, float* out,
                  std::size_t out_stride, Backend backend) noexcept {
    if (out_stride == 0) out_stride = weights.rows;
    if (!out || inputs.rows > 16 || inputs.cols != weights.cols ||
        !valid(weights) || !valid(inputs) ||
        !fits(inputs.rows, weights.rows, out_stride, sizeof(float))) return false;
    select(backend).gemm(weights, inputs, out, out_stride);
    return true;
}

} // namespace q8k
