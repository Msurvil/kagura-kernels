// SPDX-License-Identifier: MIT
#include "shuffle_internal.hpp"

#if defined(LZ4_WEIGHT_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace lz4_weight {

bool avx2_available() noexcept {
#if !defined(LZ4_WEIGHT_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    static const bool available = [] {
        int regs[4]{};
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuidex(regs, 1, 0);
        constexpr int osxsave_avx = (1 << 27) | (1 << 28);
        if ((regs[2] & osxsave_avx) != osxsave_avx || (_xgetbv(0) & 6) != 6)
            return false;
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
    }();
    return available;
#else
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

namespace {

template<std::size_t Width, bool Inverse>
void scalar(Input src, Bytes dst, std::size_t first) noexcept {
    const auto count = src.size() / Width;
    for (auto i = first; i < count; ++i) {
        for (std::size_t plane = 0; plane < Width; ++plane) {
            const auto packed = i * Width + plane;
            const auto planar = plane * count + i;
            if constexpr (Inverse) dst[packed] = src[planar];
            else dst[planar] = src[packed];
        }
    }
}

template<bool Inverse>
ErrorCode transform(Input src, Bytes dst, std::size_t width, Backend backend) noexcept {
    if (width != 2 && width != 4) return ErrorCode::invalid_width;
    if (src.size() % width != 0) return ErrorCode::incomplete_element;
    if (dst.size() < src.size()) return ErrorCode::output_too_small;

    std::size_t first = 0;
    if (backend != Backend::Scalar) {
        if (backend != Backend::Auto && backend != Backend::AVX2)
            return ErrorCode::unsupported_backend;
        if (avx2_available()) {
#if defined(LZ4_WEIGHT_HAS_AVX2)
            first = (src.size() / width / 32) * 32;
            if (first != 0) detail::shuffle_avx2(src, dst, width, Inverse);
#endif
        } else if (backend == Backend::AVX2) {
            return ErrorCode::unsupported_backend;
        }
    }
    if (width == 2) scalar<2, Inverse>(src, dst, first);
    else scalar<4, Inverse>(src, dst, first);
    return ErrorCode::ok;
}

} // namespace

ErrorCode byte_shuffle(Input src, Bytes dst, std::size_t width, Backend backend) noexcept {
    return transform<false>(src, dst, width, backend);
}

ErrorCode byte_unshuffle(Input src, Bytes dst, std::size_t width, Backend backend) noexcept {
    return transform<true>(src, dst, width, backend);
}

} // namespace lz4_weight
