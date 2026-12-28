// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>

#if defined(Q80_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace q80 {
namespace {

#if defined(Q80_AVX2)
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers regs;
    __cpuid_count(leaf, subleaf, regs.a, regs.b, regs.c, regs.d);
    return regs;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool os_has_ymm() noexcept {
    return (_xgetbv(0) & 6) == 6;
}
#endif

Backend detect() noexcept {
#if defined(Q80_AVX2)
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned avx_osxsave = (1u << 28) | (1u << 27);
    if ((cpuid(1).c & avx_osxsave) != avx_osxsave || !os_has_ymm()) return Backend::Scalar;
    const auto features = cpuid(7);
    if ((features.b & (1u << 5)) == 0) return Backend::Scalar;
#if defined(Q80_VNNI)
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVX_VNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

Backend best() noexcept {
    static const Backend detected = detect();
    return detected;
}

const detail::Kernels& kernels(Backend backend) noexcept {
    switch (resolve(backend)) {
#if defined(Q80_VNNI)
        case Backend::AVX_VNNI: return detail::vnni;
#endif
#if defined(Q80_AVX2)
        case Backend::AVX2: return detail::avx2;
#endif
        default: return detail::scalar;
    }
}

template<class T>
bool valid_span(std::size_t rows, std::size_t width, std::size_t stride) noexcept {
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(T);
    return rows == 0 || width == 0 ||
           (width <= limit && stride >= width && rows - 1 <= (limit - width) / stride);
}

}  // namespace

bool available(Backend backend) noexcept {
    switch (backend) {
        case Backend::Auto:
        case Backend::Scalar: return true;
        case Backend::AVX2: return best() != Backend::Scalar;
        case Backend::AVX_VNNI: return best() == Backend::AVX_VNNI;
        default: return false;
    }
}

Backend resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) return best();
    return available(backend) ? backend : Backend::Scalar;
}

const char* name(Backend backend) noexcept {
    switch (backend) {
        case Backend::Auto: return "Auto";
        case Backend::Scalar: return "Scalar";
        case Backend::AVX2: return "AVX2";
        case Backend::AVX_VNNI: return "AVX-VNNI";
        default: return "Unknown";
    }
}

bool quantize_q8_0(const float* src, std::size_t count, BlockQ8_0* dst, Backend backend) noexcept {
    if (count == 0) return true;
    if (!src || !dst || count % QK8_0 || !valid_span<float>(1, count, count)) return false;
    return kernels(backend).quantize(src, count / QK8_0, dst);
}

bool dequantize_q8_0(const BlockQ8_0* src, std::size_t count, float* dst) noexcept {
    if (count == 0) return true;
    if (!src || !dst || count % QK8_0 || !valid_span<float>(1, count, count)) return false;
    for (std::size_t k = 0; k < count / QK8_0; ++k, dst += QK8_0) {
        const float scale = detail::expand(src[k].d);
        for (std::size_t i = 0; i < QK8_0; ++i) dst[i] = scale * src[k].qs[i];
    }
    return true;
}

std::int32_t dot_block_q8_0(const BlockQ8_0& w, const BlockQ8_0& x, Backend backend) noexcept {
    return kernels(backend).integer_dot(w, x);
}

float dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks, Backend backend) noexcept {
    if (!blocks) return 0.0f;
    if (!w || !x || !valid_span<BlockQ8_0>(1, blocks, blocks))
        return std::numeric_limits<float>::quiet_NaN();
    return kernels(backend).dot(w, x, blocks);
}

bool gemm_q8_0_f32(MatrixViewQ8_0 w, MatrixViewQ8_0 x, float* y, std::size_t ys, Backend backend) noexcept {
    if (x.rows < 1 || x.rows > 16 || w.cols != x.cols || w.cols % QK8_0 ||
        !valid_span<float>(x.rows, w.rows, ys)) return false;
    if (!w.rows) return true;
    if (!y) return false;
    if (!w.cols) {
        for (std::size_t m = 0; m < x.rows; ++m) std::fill_n(y + m * ys, w.rows, 0.0f);
        return true;
    }
    const auto blocks = w.cols / QK8_0;
    if (!w.data || !x.data || !valid_span<BlockQ8_0>(w.rows, blocks, w.stride) ||
        !valid_span<BlockQ8_0>(x.rows, blocks, x.stride)) return false;
    kernels(backend).gemm(w, x, y, ys);
    return true;
}

}  // namespace q80
