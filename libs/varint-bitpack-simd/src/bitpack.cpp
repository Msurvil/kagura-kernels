// SPDX-License-Identifier: MIT
#include <varint_bitpack_simd.hpp>
#include "kernels.hpp"

#include <algorithm>
#include <array>

#if defined(VBS_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace vbs {
namespace {

bool detect_avx2() noexcept {
#if !defined(VBS_HAVE_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int osxsave_avx = (1 << 27) | (1 << 28);
    if ((regs[2] & osxsave_avx) != osxsave_avx || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // GCC and Clang also check OS support for saving the vector registers.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#endif
}

unsigned scalar_width(const std::uint32_t* in) noexcept {
    std::uint32_t all = 0;
    for (unsigned i = 0; i < 128; ++i) {
        all |= in[i];
    }
    return static_cast<unsigned>(std::bit_width(all));
}

// Each lane holds values lane, lane+8, ..., lane+120 in LSB-first order.
// Interleave full words across lanes, then eight half-words for an odd width.
void scalar_pack(const std::uint32_t* in, std::uint8_t* out, unsigned width) noexcept {
    if (width == 0) {
        return;
    }
    if (width == 32 && std::endian::native == std::endian::little) {
        std::memcpy(out, in, 512);
        return;
    }
    for (unsigned lane = 0; lane < 8; ++lane) {
        std::uint64_t acc = 0;
        unsigned bits = 0;
        unsigned offset = 0;
        for (unsigned i = lane; i < 128; i += 8) {
            acc |= std::uint64_t{in[i]} << bits;
            bits += width;
            if (bits >= 32) {
                detail::store_low(out + offset + 4 * lane, acc, 4);
                acc >>= 32;
                bits -= 32;
                offset += 32;
            }
        }
        if (bits != 0) {
            detail::store_low(out + offset + 2 * lane, acc, 2);
        }
    }
}

void scalar_unpack(const std::uint8_t* in, std::uint32_t* out, unsigned width) noexcept {
    if (width == 0) {
        std::fill_n(out, 128, 0u);
        return;
    }
    if (width == 32 && std::endian::native == std::endian::little) {
        std::memcpy(out, in, 512);
        return;
    }
    const auto mask = (std::uint64_t{1} << width) - 1;
    const unsigned full_bytes = (width / 2) * 32;
    for (unsigned lane = 0; lane < 8; ++lane) {
        std::uint64_t acc = 0;
        unsigned bits = 0;
        unsigned offset = 0;
        for (unsigned i = lane; i < 128; i += 8) {
            if (bits < width) {
                if (offset < full_bytes) {
                    acc |= detail::load_low(in + offset + 4 * lane, 4) << bits;
                    bits += 32;
                    offset += 32;
                } else {
                    acc |= detail::load_low(in + offset + 2 * lane, 2) << bits;
                    bits += 16;
                }
            }
            out[i] = static_cast<std::uint32_t>(acc & mask);
            acc >>= width;
            bits -= width;
        }
    }
}

constexpr detail::Kernels scalar{scalar_width, scalar_pack, scalar_unpack};

const detail::Kernels* select(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto: return &detail::auto_kernels();
    case Backend::Scalar: return &scalar;
    case Backend::AVX2:
#ifdef VBS_HAVE_AVX2
        if (BitPack128::avx2_available()) {
            return &detail::avx2;
        }
#endif
        return nullptr;
    }
    return nullptr;
}

} // namespace

bool BitPack128::avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

const detail::Kernels& detail::auto_kernels() noexcept {
#ifdef VBS_HAVE_AVX2
    if (BitPack128::avx2_available()) {
        return avx2;
    }
#endif
    return scalar;
}

unsigned BitPack128::bit_width(Input values) noexcept {
    return detail::auto_kernels().width(values.data());
}

bool BitPack128::pack(Input values, std::span<std::uint8_t> dst,
                      unsigned& width, Backend backend) noexcept {
    const auto* kernels = select(backend);
    if (!kernels) {
        return false;
    }
    const unsigned b = kernels->width(values.data());
    if (dst.size() < packed_size(b)) {
        return false;
    }
    kernels->pack(values.data(), dst.data(), b);
    width = b;
    return true;
}

bool BitPack128::unpack(std::span<const std::uint8_t> src, unsigned width,
                        Output values, Backend backend) noexcept {
    const auto* kernels = select(backend);
    if (!kernels || width > 32 || src.size() < packed_size(width)) {
        return false;
    }
    kernels->unpack(src.data(), values.data(), width);
    return true;
}

bool BitPack128::pack_frame(Input values, std::span<std::uint8_t> dst,
                            Frame& frame, Backend backend) noexcept {
    const auto base = *std::min_element(values.begin(), values.end());
    std::array<std::uint32_t, count> offsets;
    for (std::size_t i = 0; i < count; ++i) {
        offsets[i] = values[i] - base;
    }
    unsigned width;
    if (!pack(offsets, dst, width, backend)) {
        return false;
    }
    frame = {base, width};
    return true;
}

bool BitPack128::unpack_frame(std::span<const std::uint8_t> src, Frame frame,
                              Output values, Backend backend) noexcept {
    std::array<std::uint32_t, count> offsets;
    if (!unpack(src, frame.width, offsets, backend)) {
        return false;
    }
    if (*std::max_element(offsets.begin(), offsets.end()) > UINT32_MAX - frame.base) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = frame.base + offsets[i];
    }
    return true;
}

} // namespace vbs
