#include "kernels.hpp"

#include <stdexcept>

#if defined(ORTHO_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ortho {
namespace {

bool detect_avx2_fma() noexcept {
#if !defined(ORTHO_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // The compiler's CPUID probe also checks OS support for XMM/YMM state.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

double dot_scalar(detail::Row x, detail::Row y) {
    double sum = 0;
    for (std::size_t i = 0; i < x.size(); ++i) sum += x[i] * y[i];
    return sum;
}

void axpy_scalar(std::span<double> y, detail::Row x, double scale) {
    for (std::size_t i = 0; i < x.size(); ++i) y[i] += scale * x[i];
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2_fma();
    return available;
}

Backend resolve_backend(Backend requested) {
    if (requested == Backend::Auto) return avx2_available() ? Backend::AVX2 : Backend::Scalar;
    if (requested == Backend::AVX2 && !avx2_available()) {
        throw std::runtime_error("AVX2 and FMA are unavailable in this build or on this CPU/OS");
    }
    return requested;
}

detail::Kernels detail::kernels(Backend backend) {
    const Backend selected = resolve_backend(backend);
#ifdef ORTHO_HAS_AVX2
    if (selected == Backend::AVX2) return {dot_avx2, axpy_avx2};
#endif
    if (selected != Backend::Scalar) throw std::invalid_argument("unknown backend");
    return {dot_scalar, axpy_scalar};
}

} // namespace ortho
