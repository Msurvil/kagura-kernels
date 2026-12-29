// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <memory>
#include <new>

#ifdef MLA_WITH_AVX2
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mla {
namespace {

using std::size_t;

#ifdef MLA_WITH_AVX2
bool detect_avx2() noexcept {
    // CPUID.1:ECX = FMA, XSAVE, OSXSAVE, AVX, F16C. Check XCR0 before
    // entering any code built with AVX enabled, including on virtual CPUs.
    constexpr unsigned needed = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
    constexpr unsigned avx2_bit = 1u << 5;
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((static_cast<unsigned>(regs[2]) & needed) != needed) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (static_cast<unsigned>(regs[1]) & avx2_bit) != 0;
#else
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & needed) != needed) return false;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    if ((a & 6u) != 6u) return false;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & avx2_bit) != 0;
#endif
}
#endif

constexpr size_t padding = alignof(float) - 1;
// Bound every dense tensor by PTRDIFF_MAX bytes, including an FP32 cache.
constexpr size_t limit = (static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max())
                          - padding) / sizeof(float);

bool inputs_fit(const Shape& s, const Inputs& in, size_t output_size) noexcept {
    size_t width;
    switch (in.cache_type) {
    case CacheType::FP32: width = sizeof(float); break;
    case CacheType::FP16:
    case CacheType::BF16: width = sizeof(std::uint16_t); break;
    default: return false;
    }
    const auto [h, c, r, k, v, t] = s;
    return in.q_nope.size() >= h * k && in.q_pe.size() >= h * r
        && in.w_uk.size() >= h * k * c && in.w_uv.size() >= h * v * c
        && in.c_kv.size() >= t * c * width && in.k_pe.size() >= t * r * width
        && output_size >= h * v && std::isfinite(in.scale);
}

Status run(const Shape& s, const Inputs& in, std::span<float> out,
           std::span<std::byte> scratch, Backend backend, bool reference) noexcept {
    const size_t bytes = mla_scratch_bytes(s);
    if (!bytes || !inputs_fit(s, in, out.size())) return Status::InvalidArgument;
    if (scratch.size() < bytes) return Status::InsufficientScratch;
    if (backend == Backend::Auto) backend = avx2_available() ? Backend::AVX2 : Backend::Scalar;
    if (backend != Backend::Scalar && (backend != Backend::AVX2 || !avx2_available())) {
        return Status::UnsupportedBackend;
    }

    // Placement construction only starts float lifetimes in caller storage.
    void* ptr = scratch.data();
    size_t space = scratch.size();
    const size_t payload = bytes - padding;
    std::align(alignof(float), payload, ptr, space);
    auto* work = ::new (ptr) float[payload / sizeof(float)];
    const float scale = in.scale == 0.0f
        ? 1.0f / std::sqrt(static_cast<float>(s.d_nope + s.d_rope)) : in.scale;
#ifdef MLA_WITH_AVX2
    if (backend == Backend::AVX2) {
        detail::run_avx2(s, in, out.data(), work, scale, reference);
        return Status::Success;
    }
#endif
    if (reference) detail::explicit_mla<detail::Scalar>(s, in, out.data(), work, scale);
    else detail::absorbed<detail::Scalar>(s, in, out.data(), work, scale);
    return Status::Success;
}

} // namespace

bool avx2_available() noexcept {
#ifdef MLA_WITH_AVX2
    static const bool available = detect_avx2();
    return available;
#else
    return false;
#endif
}

std::size_t mla_scratch_bytes(const Shape& s) noexcept {
    const auto [h, c, r, k, v, t] = s;
    if (!h || !c || !r || !k || !v || !t) return 0;
    if (h > limit / c || h * c > limit / std::max(k, v) || h > limit / r
        || t > limit / std::max(c, r)) return 0;
    // Each dimension and h*c now fit in 'limit', leaving room for these additions.
    const size_t elements = c + r + std::max(2 * h * (c + 1), k + v);
    if (elements > limit) return 0;
    return elements * sizeof(float) + padding;
}

Status mla_decode(const Shape& s, const Inputs& in, std::span<float> out,
                  std::span<std::byte> scratch, Backend backend) noexcept {
    return run(s, in, out, scratch, backend, false);
}

Status mla_decode_explicit(const Shape& s, const Inputs& in, std::span<float> out,
                           std::span<std::byte> scratch, Backend backend) noexcept {
    return run(s, in, out, scratch, backend, true);
}

} // namespace mla
