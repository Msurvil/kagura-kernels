#include "kernels.hpp"

#include <functional>

#if defined(VNNI_HAVE_SIMD)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace vnni {
namespace {

#if defined(VNNI_HAVE_SIMD)
struct Registers {
    unsigned eax, ebx, ecx, edx;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 0x6u) == 0x6u;
}

Backend detect() noexcept {
    if (cpuid(0).eax < 7) {
        return Backend::scalar;
    }
    // FMA, OSXSAVE, AVX and F16C. Never execute XGETBV before checking OSXSAVE.
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
    if ((cpuid(1).ecx & required) != required || !ymm_enabled()) {
        return Backend::scalar;
    }
    const auto features = cpuid(7);
    if ((features.ebx & (1u << 5)) == 0) {
        return Backend::scalar;
    }
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4)) != 0) {
        return Backend::avx_vnni;
    }
    return Backend::avx2;
}
#endif

const detail::Kernels* select(Backend backend) noexcept {
    if (backend == Backend::automatic) {
        backend = best_backend();
    }
    if (backend == Backend::scalar) {
        return &detail::scalar;
    }
#if defined(VNNI_HAVE_SIMD)
    if (backend == Backend::avx2 && best_backend() != Backend::scalar) {
        return &detail::avx2;
    }
    if (backend == Backend::avx_vnni && best_backend() == Backend::avx_vnni) {
        return &detail::avx_vnni;
    }
#endif
    return nullptr;
}

template<class A, class B>
bool overlaps(std::span<A> a, std::span<B> b) noexcept {
    const std::less<const void*> before;
    return !a.empty() && !b.empty() &&
           before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

template<class In, class Out>
Status convert(std::span<const In> src, std::span<Out> dst, Backend backend,
               detail::Convert<In, Out> detail::Kernels::*kernel) noexcept {
    if (src.size() != dst.size()) {
        return Status::size_mismatch;
    }
    if (overlaps(src, dst)) {
        return Status::overlap;
    }
    const auto* kernels = select(backend);
    if (!kernels) {
        return Status::unsupported_backend;
    }
    (kernels->*kernel)(src.data(), dst.data(), src.size());
    return Status::ok;
}

template<class T>
Status accumulate(Shape shape, std::span<const T> experts, std::span<const float> weights,
                  std::span<float> out, Backend backend,
                  detail::Accumulate<T> detail::Kernels::*kernel) noexcept {
    // Validate the bounded dimensions before multiplying any user-supplied sizes.
    if (shape.rows < 1 || shape.rows > 8 || shape.top_k < 6 || shape.top_k > 8) {
        return Status::invalid_shape;
    }
    const auto count = shape.rows * shape.top_k;
    if (experts.size() != count * hidden_size || weights.size() != count ||
        out.size() != shape.rows * hidden_size) {
        return Status::size_mismatch;
    }
    if (overlaps(experts, out) || overlaps(weights, out)) {
        return Status::overlap;
    }
    const auto* kernels = select(backend);
    if (!kernels) {
        return Status::unsupported_backend;
    }
    (kernels->*kernel)(shape, experts.data(), weights.data(), out.data());
    return Status::ok;
}

} // namespace

Backend best_backend() noexcept {
#if defined(VNNI_HAVE_SIMD)
    static const Backend chosen = detect();
    return chosen;
#else
    return Backend::scalar;
#endif
}

bool available(Backend backend) noexcept { return select(backend) != nullptr; }

Status bf16_to_f32(std::span<const std::uint16_t> src, std::span<float> dst, Backend b) noexcept {
    return convert(src, dst, b, &detail::Kernels::bf16_to_f32);
}

Status fp16_to_f32(std::span<const std::uint16_t> src, std::span<float> dst, Backend b) noexcept {
    return convert(src, dst, b, &detail::Kernels::fp16_to_f32);
}

Status f32_to_bf16(std::span<const float> src, std::span<std::uint16_t> dst, Backend b) noexcept {
    return convert(src, dst, b, &detail::Kernels::f32_to_bf16);
}

Status f32_to_fp16(std::span<const float> src, std::span<std::uint16_t> dst, Backend b) noexcept {
    return convert(src, dst, b, &detail::Kernels::f32_to_fp16);
}

Status accumulate_bf16(Shape s, std::span<const std::uint16_t> x, std::span<const float> w,
                       std::span<float> out, Backend b) noexcept {
    return accumulate(s, x, w, out, b, &detail::Kernels::accumulate_bf16);
}

Status accumulate_fp16(Shape s, std::span<const std::uint16_t> x, std::span<const float> w,
                       std::span<float> out, Backend b) noexcept {
    return accumulate(s, x, w, out, b, &detail::Kernels::accumulate_fp16);
}

Status accumulate_f32(Shape s, std::span<const float> x, std::span<const float> w,
                      std::span<float> out, Backend b) noexcept {
    return accumulate(s, x, w, out, b, &detail::Kernels::accumulate_f32);
}

} // namespace vnni
