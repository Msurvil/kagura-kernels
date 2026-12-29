// SPDX-License-Identifier: MIT
#include "kernel.hpp"

#include <limits>

#if defined(TQ1_HAVE_AVX2)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace tq1 {
namespace {
#if defined(TQ1_HAVE_AVX2)
struct Registers { unsigned eax, ebx, ecx, edx; };

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers regs;
    __cpuid_count(leaf, subleaf, regs.eax, regs.ebx, regs.ecx, regs.edx);
    return regs;
#endif
}

#if !defined(_MSC_VER) || defined(__clang__)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6u) == 6u;  // XMM and YMM state managed by OS
}
#endif

Backend detect() noexcept {
#if defined(TQ1_HAVE_AVX2)
    if (cpuid(0).eax < 7) return Backend::Scalar;
    constexpr auto required = (1u << 23) | (1u << 27) | (1u << 28); // POPCNT, OSXSAVE, AVX
    if ((cpuid(1).ecx & required) != required || !ymm_enabled()) return Backend::Scalar;
    const auto features = cpuid(7);
    if ((features.ebx & (1u << 5)) == 0) return Backend::Scalar;
#if defined(TQ1_HAVE_AVXVNNI)
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4)) != 0) return Backend::AVXVNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

detail::Kernel* resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    switch (backend) {
        case Backend::Scalar: return detail::scalar;
#if defined(TQ1_HAVE_AVX2)
        case Backend::AVX2:
            return best_backend() != Backend::Scalar ? detail::avx2 : nullptr;
#endif
#if defined(TQ1_HAVE_AVXVNNI)
        case Backend::AVXVNNI:
            return best_backend() == Backend::AVXVNNI ? detail::avx_vnni : nullptr;
#endif
        default: return nullptr;
    }
}
}  // namespace

Backend best_backend() noexcept {
    static const Backend selected = detect();
    return selected;
}

bool backend_available(Backend backend) noexcept { return resolve(backend) != nullptr; }

const char* backend_name(Backend backend) noexcept {
    switch (backend) {
        case Backend::Auto: return "Auto";
        case Backend::Scalar: return "Scalar";
        case Backend::AVX2: return "AVX2";
        case Backend::AVXVNNI: return "AVX-VNNI";
        default: return "Unknown";
    }
}

bool gemv_tq1_q8(const BlockTQ1* weights, const BlockQ8* activations,
                 float* output, std::size_t m, std::size_t n, std::size_t k,
                 Backend backend) noexcept {
    if (!weights || !activations || !output || !m || m > max_batch ||
        !n || !k || k % block_size != 0) return false;
    const auto blocks = k / block_size;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (n > limit / sizeof(BlockTQ1) / blocks || m > limit / sizeof(BlockQ8) / blocks ||
        n > limit / sizeof(float) / m) return false;
    const auto kernel = resolve(backend);
    if (!kernel) return false;
    kernel(weights, activations, output, m, n, blocks);
    return true;
}
}  // namespace tq1
