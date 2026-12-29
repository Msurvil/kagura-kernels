// SPDX-License-Identifier: MIT
#include "kernels.hpp"
#include <stdexcept>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace dspark {
namespace {
struct Registers { unsigned a, b, c, d; };
Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {unsigned(r[0]), unsigned(r[1]), unsigned(r[2]), unsigned(r[3])};
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

unsigned xcr0_low() noexcept {
#if defined(_MSC_VER)
    return static_cast<unsigned>(_xgetbv(0));
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return lo;
#endif
}

Backend detect() noexcept {
    if (cpuid(0).a < 7) return Backend::scalar;
    constexpr unsigned needed = (1u << 27) | (1u << 28); // OSXSAVE and AVX
    if ((cpuid(1).c & needed) != needed || (xcr0_low() & 6) != 6) return Backend::scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::scalar;
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::vnni;
    return Backend::avx2;
}
const Backend best = detect();
} // namespace

bool supported(Backend backend) noexcept {
    switch (backend) {
    case Backend::automatic:
    case Backend::scalar: return true;
    case Backend::avx2: return best == Backend::avx2 || best == Backend::vnni;
    case Backend::vnni: return best == Backend::vnni;
    }
    return false;
}

const char* name(Backend backend) noexcept {
    switch (backend) {
    case Backend::automatic: return "auto";
    case Backend::scalar: return "Scalar";
    case Backend::avx2: return "AVX2";
    case Backend::vnni: return "AVX-VNNI";
    }
    return "unknown";
}

Backend detail::resolve(Backend backend) {
    if (!supported(backend)) throw std::invalid_argument("Requested CPU backend unavailable");
    return backend == Backend::automatic ? best : backend;
}
detail::Kernel detail::kernel(Backend backend) {
    switch (resolve(backend)) {
    case Backend::avx2: return avx2;
    case Backend::vnni: return vnni;
    default: return scalar;
    }
}
} // namespace dspark
