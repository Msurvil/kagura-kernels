// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <limits>

#if defined(MXFP4_X86)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mxfp4 {
namespace {

#if defined(MXFP4_X86)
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
    Registers r;
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool xmm_ymm_enabled() noexcept {
    return (_xgetbv(0) & 6u) == 6u;
}
#endif

Backend detect() noexcept {
#if defined(MXFP4_X86)
    if (cpuid(0).eax < 7) return Backend::scalar;
    constexpr unsigned fma_osxsave_avx = (1u << 12) | (1u << 27) | (1u << 28);
    if ((cpuid(1).ecx & fma_osxsave_avx) != fma_osxsave_avx || !xmm_ymm_enabled())
        return Backend::scalar;

    const auto features = cpuid(7);
    if (!(features.ebx & (1u << 5))) return Backend::scalar;
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return Backend::avx_vnni;
    return Backend::avx2;
#else
    return Backend::scalar;
#endif
}

}  // namespace

Backend best_backend() noexcept {
    static const Backend detected = detect();
    return detected;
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

std::size_t required_blocks(std::size_t tokens, std::size_t width) noexcept {
    if (tokens == 0 || tokens > max_tokens || width == 0) return 0;
    const auto pitch = 1 + (width - 1) / block_size;
    if (pitch > std::numeric_limits<std::size_t>::max() / sizeof(BlockQ8_32) / tokens)
        return 0;
    return tokens * pitch;
}

Q8Cache quantize_once(std::span<const float> input, std::size_t tokens, std::size_t width,
                      std::span<BlockQ8_32> storage, Backend backend, std::size_t stride) noexcept {
    const auto count = required_blocks(tokens, width);
    if (stride == 0) stride = width;
    if (!count || storage.size() < count || input.size() < width || stride < width ||
        tokens - 1 > (input.size() - width) / stride || !available(backend))
        return {};

    if (backend == Backend::automatic) backend = best_backend();
    auto* quantize = detail::quantize_scalar;
#if defined(MXFP4_X86)
    if (backend != Backend::scalar) quantize = detail::quantize_avx2;
#endif
    quantize(input.data(), tokens, width, stride, storage.data());

    Q8Cache cache;
    cache.blocks_ = storage.first(count);
    cache.tokens_ = tokens;
    cache.width_ = width;
    cache.pitch_ = count / tokens;
    cache.backend_ = backend;
    return cache;
}

bool Q8Cache::apply_expert(std::span<const BlockMXFP4> weights, std::size_t rows,
                           std::span<float> output) const noexcept {
    if (!*this || rows == 0 || rows > weights.size() / pitch_ || rows > output.size() / tokens_)
        return false;

    auto* apply = detail::apply_scalar;
#if defined(MXFP4_X86)
    if (backend_ == Backend::avx2) apply = detail::apply_avx2;
    if (backend_ == Backend::avx_vnni) apply = detail::apply_vnni;
#endif
    apply(blocks_.data(), tokens_, pitch_, weights.data(), rows, output.data());
    return true;
}

}  // namespace mxfp4
