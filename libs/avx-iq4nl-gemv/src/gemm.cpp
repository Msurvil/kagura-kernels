// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>

#if defined(IQ4NL_HAVE_AVX2) || defined(IQ4NL_HAVE_AVX_VNNI)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace iq4nl {
namespace {

struct Features {
    bool avx2;
    bool avx_vnni;
};

#if defined(IQ4NL_HAVE_AVX2) || defined(IQ4NL_HAVE_AVX_VNNI)
struct Registers {
    unsigned eax, ebx, ecx, edx;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers regs{};
    __cpuid_count(leaf, subleaf, regs.eax, regs.ebx, regs.ecx, regs.edx);
    return regs;
#endif
}

bool os_saves_ymm() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
#endif
}
#endif

Features detect() noexcept {
    Features result{};
#if defined(IQ4NL_HAVE_AVX2) || defined(IQ4NL_HAVE_AVX_VNNI)
    constexpr unsigned xsave_osxsave_avx = (1u << 26) | (1u << 27) | (1u << 28);
    if (cpuid(0).eax < 7 || (cpuid(1).ecx & xsave_osxsave_avx) != xsave_osxsave_avx ||
        !os_saves_ymm()) {
        return result;
    }
    const auto leaf7 = cpuid(7);
    if ((leaf7.ebx & (1u << 5)) == 0) {
        return result;
    }
#if defined(IQ4NL_HAVE_AVX2)
    result.avx2 = true;
#endif
#if defined(IQ4NL_HAVE_AVX_VNNI)
    result.avx_vnni = leaf7.eax >= 1 && (cpuid(7, 1).eax & (1u << 4)) != 0;
#endif
#endif
    return result;
}

const Features& features() noexcept {
    static const Features detected = detect();
    return detected;
}

void scalar(MatrixViewIQ4NL w, const BlockQ8_0* x, std::size_t m, float* y) noexcept {
    const std::size_t stride = w.cols / QK;
    for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t r = 0; r < w.rows; ++r) {
            // Match the SIMD grouping to keep FP32 reduction order reproducible.
            float sums[8]{};
            for (std::size_t b = 0; b < stride; ++b) {
                const auto& weight = w.blocks[r * stride + b];
                const auto& input = x[a * stride + b];
                const float d = detail::scale(weight.d) * detail::scale(input.d);
                for (std::size_t lane = 0; lane < 4; ++lane) {
                    int lo = 0;
                    int hi = 0;
                    for (std::size_t j = 4 * lane; j < 4 * lane + 4; ++j) {
                        lo += kvalues_iq4nl[weight.qs[j] & 15] * input.qs[j];
                        hi += kvalues_iq4nl[weight.qs[j] >> 4] * input.qs[j + 16];
                    }
                    sums[lane] += static_cast<float>(lo) * d;
                    sums[lane + 4] += static_cast<float>(hi) * d;
                }
            }
            for (std::size_t i = 0; i < 4; ++i) {
                sums[i] += sums[i + 4];
            }
            y[a * w.rows + r] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
        }
    }
}

detail::Kernel* resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) {
        backend = best_backend();
    }
    switch (backend) {
    case Backend::Scalar: return scalar;
#if defined(IQ4NL_HAVE_AVX2)
    case Backend::AVX2: return features().avx2 ? detail::avx2 : nullptr;
#endif
#if defined(IQ4NL_HAVE_AVX_VNNI)
    case Backend::AVX_VNNI: return features().avx_vnni ? detail::avx_vnni : nullptr;
#endif
    default: return nullptr;
    }
}

bool valid(MatrixViewIQ4NL w, std::size_t m, std::span<float> y) noexcept {
    // Check extents by division before multiplying any caller-supplied sizes.
    return m >= 1 && m <= 16 && w.cols % QK == 0 && w.rows <= y.size() / m &&
           (w.rows == 0 || w.cols / QK <= w.blocks.size() / w.rows);
}

} // namespace

Backend best_backend() noexcept {
    const auto& cpu = features();
    if (cpu.avx_vnni) {
        return Backend::AVX_VNNI;
    }
    return cpu.avx2 ? Backend::AVX2 : Backend::Scalar;
}

bool available(Backend backend) noexcept {
    return resolve(backend) != nullptr;
}

bool gemm(MatrixViewIQ4NL w, std::span<const BlockQ8_0> x, std::size_t m,
          std::span<float> y, Backend backend) noexcept {
    const auto kernel = resolve(backend);
    if (!kernel || !valid(w, m, y) || w.cols / QK > x.size() / m) {
        return false;
    }
    if (w.cols == 0) {
        std::fill_n(y.begin(), m * w.rows, 0.0f);
    } else if (w.rows != 0) {
        kernel(w, x.data(), m, y.data());
    }
    return true;
}

bool gemm(MatrixViewIQ4NL w, std::span<const float> x, std::size_t m,
          std::span<float> y, std::span<BlockQ8_0> scratch, Backend backend) noexcept {
    if (!valid(w, m, y) || w.cols > x.size() / m || !available(backend) ||
        !quantize_q8_0(x.first(m * w.cols), scratch)) {
        return false;
    }
    return gemm(w, scratch, m, y, backend);
}

bool gemm_reference(MatrixViewIQ4NL w, std::span<const float> x, std::size_t m,
                    std::span<float> y) noexcept {
    if (!valid(w, m, y) || w.cols > x.size() / m) {
        return false;
    }
    const std::size_t stride = w.cols / QK;
    for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t r = 0; r < w.rows; ++r) {
            float sum = 0;
            for (std::size_t b = 0; b < stride; ++b) {
                const auto& weight = w.blocks[r * stride + b];
                const float d = detail::scale(weight.d);
                for (std::size_t j = 0; j < QK; ++j) {
                    const auto packed = weight.qs[j % 16];
                    const auto index = j < 16 ? packed & 15 : packed >> 4;
                    const float value = d * kvalues_iq4nl[index];
                    sum += value * x[a * w.cols + b * QK + j];
                }
            }
            y[a * w.rows + r] = sum;
        }
    }
    return true;
}

} // namespace iq4nl
