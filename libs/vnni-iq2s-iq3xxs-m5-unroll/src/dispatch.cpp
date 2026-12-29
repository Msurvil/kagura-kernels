#include "kernel.hpp"

#include <algorithm>

#if defined(VNNI_IQ_X86)
#  include <immintrin.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace vnni_iq {
namespace {

#if defined(VNNI_IQ_X86)
struct registers { unsigned eax, ebx, ecx, edx; };

registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int info[4];
    __cpuidex(info, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(info[0]), static_cast<unsigned>(info[1]),
            static_cast<unsigned>(info[2]), static_cast<unsigned>(info[3])};
#else
    registers r{};
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6;
}

backend detect() noexcept {
    if (cpuid(0).eax < 7) return backend::scalar;
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if ((cpuid(1).ecx & required) != required || !ymm_enabled()) return backend::scalar;
    const auto extended = cpuid(7);
    if (!(extended.ebx & (1u << 5))) return backend::scalar;
    if (extended.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return backend::avx_vnni;
    return backend::avx2;
}
#endif

template<class W>
status multiply(std::span<const W> weights, std::span<const q8_k> x,
                std::span<float> out, options opts) noexcept {
    if (opts.m == 0 || opts.m > max_m ||
        (opts.tile != row_tile::one && opts.tile != row_tile::two)) {
        return status::invalid_options;
    }
    if (out.size() % opts.m || x.size() % opts.m) return status::invalid_shape;
    const auto rows = out.size() / opts.m;
    const auto blocks = x.size() / opts.m;
    if (blocks == 0 ? !weights.empty() :
        weights.size() % blocks != 0 || weights.size() / blocks != rows) {
        return status::invalid_shape;
    }
    if (opts.isa == backend::automatic) opts.isa = best_backend();
    if (!supported(opts.isa)) return status::unsupported_backend;
    if (rows == 0) return status::ok;
    if (blocks == 0) {
        std::fill(out.begin(), out.end(), 0.0f);
        return status::ok;
    }

    const detail::problem<W> p{weights.data(), x.data(), out.data(), rows, blocks};
#if defined(VNNI_IQ_X86)
    if (opts.isa == backend::avx_vnni) detail::avx_vnni(p, opts);
    else if (opts.isa == backend::avx2) detail::avx2(p, opts);
    else
#endif
    detail::scalar(p, opts);
    return status::ok;
}

} // namespace

backend best_backend() noexcept {
#if defined(VNNI_IQ_X86)
    static const backend best = detect();
    return best;
#else
    return backend::scalar;
#endif
}

bool supported(backend isa) noexcept {
    switch (isa) {
        case backend::automatic:
        case backend::scalar: return true;
        case backend::avx2: return best_backend() != backend::scalar;
        case backend::avx_vnni: return best_backend() == backend::avx_vnni;
    }
    return false;
}

status gemv(std::span<const iq2_s> w, std::span<const q8_k> x, std::span<float> out,
            options opts) noexcept {
    return multiply(w, x, out, opts);
}

status gemv(std::span<const iq3_xxs> w, std::span<const q8_k> x, std::span<float> out,
            options opts) noexcept {
    return multiply(w, x, out, opts);
}

} // namespace vnni_iq
