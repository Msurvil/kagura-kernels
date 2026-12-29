// SPDX-License-Identifier: MIT
#include "cpu.hpp"
#include "kernels.hpp"

namespace kv_int8 {

Backend best_backend() noexcept {
#ifdef KV_HAVE_AVX2
    static const Backend best = [] {
        const auto cpu = detail::detect_cpu();
        if (!cpu.avx2_fma) return Backend::Scalar;
#ifdef KV_HAVE_VNNI
        if (cpu.avx_vnni) return Backend::AVXVNNI;
#endif
        return Backend::AVX2;
    }();
    return best;
#else
    return Backend::Scalar;
#endif
}

bool is_supported(Backend b) noexcept {
    switch (b) {
        case Backend::Auto:
        case Backend::Scalar: return true;
        case Backend::AVX2: return best_backend() != Backend::Scalar;
        case Backend::AVXVNNI: return best_backend() == Backend::AVXVNNI;
    }
    return false;
}

namespace detail {
template<class Row>
const Kernels<Row>& kernels(Backend b) noexcept {
#ifdef KV_HAVE_AVX2
    if (b != Backend::Scalar && best_backend() != Backend::Scalar)
        return std::get<Kernels<Row>>(avx2_tables);
#else
    (void)b;
#endif
    return std::get<Kernels<Row>>(scalar_tables);
}

#define KV_INSTANTIATE(D) \
    template const Kernels<Sym<D>>& kernels(Backend) noexcept; \
    template const Kernels<Asym<D>>& kernels(Backend) noexcept
KV_INSTANTIATE(64);
KV_INSTANTIATE(128);
KV_INSTANTIATE(192);
KV_INSTANTIATE(256);
#undef KV_INSTANTIATE

int dot_signed(const std::int8_t* q, const std::int8_t* k, std::size_t d, Backend b) noexcept {
#ifdef KV_HAVE_AVX2
    if (b != Backend::Scalar && best_backend() != Backend::Scalar) {
#ifdef KV_HAVE_VNNI
        if (b != Backend::AVX2 && best_backend() == Backend::AVXVNNI) return vnni_dot(q, k, d);
#endif
        return avx2_dot(q, k, d);
    }
#else
    (void)b;
#endif
    return scalar_dot(q, k, d);
}

} // namespace detail
} // namespace kv_int8
