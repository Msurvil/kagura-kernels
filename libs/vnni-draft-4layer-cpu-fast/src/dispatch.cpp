#include "internal.hpp"

#include <cmath>
#include <stdexcept>

#if defined(DRAFT_X86)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace vnni_draft {
namespace {

#if defined(DRAFT_X86)
struct Registers { unsigned eax, ebx, ecx, edx; };

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

bool ymm_enabled() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (low & 6) == 6;
#endif
}
#endif

Backend detect() noexcept {
#if defined(DRAFT_X86)
    if (cpuid(0).eax < 7) return Backend::scalar;
    constexpr unsigned required = (1u << 27) | (1u << 28) | (1u << 12); // OSXSAVE, AVX, FMA
    if ((cpuid(1).ecx & required) != required || !ymm_enabled()) return Backend::scalar;
    const auto features = cpuid(7);
    if (!(features.ebx & (1u << 5))) return Backend::scalar;
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return Backend::avx_vnni;
    return Backend::avx2;
#else
    return Backend::scalar;
#endif
}

float scalar_dot(const Mxfp4* weights, const Q8* x, std::size_t count) noexcept {
    // Match the eight independent SIMD lanes and their reduction order.
    float lanes[8]{};
    for (std::size_t i = 0; i < count; ++i) {
        const float scale = detail::scales[weights[i].exponent] * x[i].scale;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (std::size_t j = 4 * lane; j < 4 * lane + 4; j += 2) {
                const auto pair = weights[i].packed[j / 2];
                sum += detail::twice[pair & 15] * x[i].values[j]
                     + detail::twice[pair >> 4] * x[i].values[j + 1];
            }
            lanes[lane] = std::fma(0.5f * static_cast<float>(sum), scale, lanes[lane]);
        }
    }
    for (int j = 0; j < 4; ++j) lanes[j] += lanes[j + 4];
    return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
}

} // namespace

Backend best_backend() noexcept {
    static const Backend result = detect();
    return result;
}

bool available(Backend backend) noexcept {
    switch (backend) {
        case Backend::automatic:
        case Backend::scalar: return true;
        case Backend::avx2: return best_backend() != Backend::scalar;
        case Backend::avx_vnni: return best_backend() == Backend::avx_vnni;
    }
    return false;
}

detail::Kernel detail::resolve(Backend backend) {
    if (backend == Backend::automatic) backend = best_backend();
    if (!available(backend)) throw std::invalid_argument("unsupported CPU backend");
#if defined(DRAFT_X86)
    if (backend == Backend::avx_vnni) return vnni_dot;
    if (backend == Backend::avx2) return avx2_dot;
#endif
    return scalar_dot;
}

float dot(std::span<const Mxfp4> weights, std::span<const Q8> activation, Backend backend) {
    if (weights.size() != activation.size()) throw std::invalid_argument("dot block count mismatch");
    return detail::resolve(backend)(weights.data(), activation.data(), weights.size());
}

} // namespace vnni_draft
