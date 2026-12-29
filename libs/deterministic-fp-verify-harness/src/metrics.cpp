#include "kernels.hpp"

#include <bit>
#include <cstdint>

#if defined(FPVERIFY_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace fpverify {
namespace {

bool detect_avx2() noexcept {
#if !defined(FPVERIFY_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int cpu[4]{};
    __cpuid(cpu, 0);
    if (cpu[0] < 7) return false;
    __cpuidex(cpu, 1, 0);
    constexpr int features = (1 << 27) | (1 << 28) | (1 << 12); // OSXSAVE, AVX, FMA
    if ((cpu[2] & features) != features || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(cpu, 7, 0);
    return (cpu[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include OS support for saving XMM/YMM in their AVX tests.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

void check_sizes(Values p, Values q) {
    if (p.empty() || p.size() != q.size())
        throw std::invalid_argument("expected nonempty tensors of the same size");
}

detail::Top top_scalar(Values x) {
    detail::Top top;
    bool invalid = false;
    for (std::size_t i = 0; i < x.size(); ++i) {
        invalid |= (std::bit_cast<std::uint32_t>(x[i]) & 0x7f800000u) == 0x7f800000u;
        top.add(x[i], i);
    }
    if (invalid) detail::nonfinite();
    return top;
}

LogitMetrics logit_scalar(Values p, Values q) {
    auto pt = top_scalar(p);
    auto qt = top_scalar(q);
    const double mp = pt.value[0], mq = qt.value[0];
    double sp = 0, sq = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        sp += std::exp(p[i] - mp);
        sq += std::exp(q[i] - mq);
    }
    const double offset = std::log(sq) - std::log(sp);
    detail::Divergence result;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double x = p[i] - mp, y = q[i] - mq;
        result.add(std::exp(x) / sp, std::exp(y) / sq, (x - y) + offset);
    }
    return result.finish(pt, qt);
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

Backend resolve_backend(Backend backend) {
    if (backend == Backend::Auto) return avx2_available() ? Backend::AVX2 : Backend::Scalar;
    if (backend == Backend::Scalar) return backend;
    if (backend == Backend::AVX2 && avx2_available()) return backend;
    throw std::invalid_argument("requested backend is unavailable");
}

VectorMetrics vector_metrics(Values p, Values q, Backend backend) {
    check_sizes(p, q);
    backend = resolve_backend(backend);
#ifdef FPVERIFY_HAS_AVX2
    if (backend == Backend::AVX2) return detail::vector_avx2(p, q);
#endif
    detail::Sums sums;
    for (std::size_t i = 0; i < p.size(); ++i) sums.add(p[i], q[i]);
    return sums.finish(p.size());
}

LogitMetrics logit_metrics(Values p, Values q, Backend backend) {
    check_sizes(p, q);
    backend = resolve_backend(backend);
#ifdef FPVERIFY_HAS_AVX2
    if (backend == Backend::AVX2) return detail::logit_avx2(p, q);
#endif
    return logit_scalar(p, q);
}

} // namespace fpverify
