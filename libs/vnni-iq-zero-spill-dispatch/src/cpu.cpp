#include "internal.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace vnni_iq {
namespace {

struct Features {
    unsigned a, b, c, d;
};

Features query(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int data[4];
    __cpuidex(data, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(data[0]), static_cast<unsigned>(data[1]),
            static_cast<unsigned>(data[2]), static_cast<unsigned>(data[3])};
#else
    Features result;
    __cpuid_count(leaf, subleaf, result.a, result.b, result.c, result.d);
    return result;
#endif
}

Backend detect() noexcept {
    if (query(0).a < 7) return Backend::scalar;
    constexpr unsigned state = (1u << 27) | (1u << 28);
    if ((query(1).c & state) != state) return Backend::scalar;
#if defined(_MSC_VER)
    const auto xcr = _xgetbv(0);
#else
    unsigned xcr, high;
    asm volatile("xgetbv" : "=a"(xcr), "=d"(high) : "c"(0));
#endif
    if ((xcr & 6) != 6) return Backend::scalar;
    const auto leaf = query(7);
    if (!(leaf.b & (1u << 5))) return Backend::scalar;
    if (leaf.a >= 1 && (query(7, 1).a & (1u << 4))) return Backend::avx_vnni;
    return Backend::avx2;
}

} // namespace

Backend best_backend() noexcept {
    static const auto result = detect();
    return result;
}

bool available(Backend backend) noexcept {
    if (backend == Backend::automatic || backend == Backend::scalar) return true;
    return backend == best_backend() ||
           (backend == Backend::avx2 && best_backend() == Backend::avx_vnni);
}

} // namespace vnni_iq
