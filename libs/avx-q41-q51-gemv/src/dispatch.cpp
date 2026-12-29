// SPDX-License-Identifier: MIT
#include "internal.hpp"

#ifdef QGEMV_HAS_AVX2
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace qgemv {
namespace {

#ifdef QGEMV_HAS_AVX2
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

#if !defined(_MSC_VER) || defined(__clang__)
__attribute__((target("xsave")))
#endif
bool os_saves_ymm() noexcept {
    return (_xgetbv(0) & 6) == 6;  // OS preserves both XMM and YMM state.
}
#endif

Backend detect() noexcept {
#ifdef QGEMV_HAS_AVX2
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
    // FMA, OSXSAVE, AVX and F16C. XGETBV is only legal after OSXSAVE.
    if ((cpuid(1).c & required) != required || !os_saves_ymm()) return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#ifdef QGEMV_HAS_VNNI
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVX_VNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

const detail::Kernels* resolve(Backend requested) noexcept {
    const auto best = best_backend();
    if (requested == Backend::Auto) requested = best;
    if (requested == Backend::Scalar) return &detail::scalar;
#ifdef QGEMV_HAS_AVX2
    if (requested == Backend::AVX2 && best != Backend::Scalar) return &detail::avx2;
#endif
#ifdef QGEMV_HAS_VNNI
    if (requested == Backend::AVX_VNNI && best == Backend::AVX_VNNI) return &detail::vnni;
#endif
    return nullptr;
}

template<class Weight>
bool run(const Weight* w, const BlockQ8_1* x, float* y, std::size_t n, std::size_t k,
         std::size_t m, Backend backend) noexcept {
    if (!w || !x || !y || !n || !m || m > max_batch || !k || k % QK != 0) return false;
    const auto blocks = k / QK;
    if (n > detail::max_bytes / sizeof(float) / m ||
        n > detail::max_bytes / sizeof(Weight) / blocks ||
        blocks > detail::max_bytes / sizeof(BlockQ8_1) / m) return false;
    const auto* kernels = resolve(backend);
    if (!kernels) return false;
    if constexpr (std::is_same_v<Weight, BlockQ4_1>) {
        kernels->q4(w, x, y, n, blocks, m);
    } else {
        kernels->q5(w, x, y, n, blocks, m);
    }
    return true;
}

}  // namespace

Backend best_backend() noexcept {
    static const Backend selected = detect();
    return selected;
}

bool is_supported(Backend backend) noexcept { return resolve(backend) != nullptr; }

const char* backend_name(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto: return "Auto";
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVX_VNNI: return "AVX-VNNI";
    }
    return "Unknown";
}

bool quantize_q8_1(const float* src, BlockQ8_1* dst, std::size_t count, Backend backend) noexcept {
    if (!src || !dst || !detail::valid_count(count)) return false;
    const auto* kernels = resolve(backend);
    if (!kernels) return false;
    kernels->quantize(src, dst, count / QK);
    return true;
}

bool gemm(const BlockQ4_1* w, const BlockQ8_1* x, float* y, std::size_t n, std::size_t k,
          std::size_t m, Backend backend) noexcept {
    return run(w, x, y, n, k, m, backend);
}

bool gemm(const BlockQ5_1* w, const BlockQ8_1* x, float* y, std::size_t n, std::size_t k,
          std::size_t m, Backend backend) noexcept {
    return run(w, x, y, n, k, m, backend);
}

}  // namespace qgemv
