#include "kernels.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ragged {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

bf16 to_bf16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<bf16>((bits >> 16) | 0x40U); // Quiet NaN, even if payload was low.
    }
    return static_cast<bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

float from_bf16(bf16 bits) noexcept {
    return std::bit_cast<float>(std::uint32_t{bits} << 16);
}

fp8_e4m3 to_fp8(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 24) & 0x80U;
    const auto mag = bits & 0x7fffffffU;
    if (mag > 0x7f800000U) return static_cast<fp8_e4m3>(sign | 0x7fU);
    if (mag >= std::bit_cast<std::uint32_t>(448.0f)) {
        return static_cast<fp8_e4m3>(sign | 0x7eU);
    }
    if (mag <= std::bit_cast<std::uint32_t>(0x1p-10f)) {
        return static_cast<fp8_e4m3>(sign);
    }

    // Normal magnitudes lose 20 fraction bits. Below 2^-6 the grid is
    // uniform with spacing 2^-9, so keep shifting the implicit leading one.
    const auto exponent = mag >> 23;
    const bool subnormal = exponent < 121U;
    const auto shift = subnormal ? 20U + 121U - exponent : 20U;
    const auto significand = subnormal ? (mag & 0x7fffffU) | 0x800000U
                                       : mag - (120U << 23);
    auto rounded = significand >> shift;
    const auto remainder = significand - (rounded << shift);
    const auto half = 1U << (shift - 1U);
    if (remainder > half || (remainder == half && (rounded & 1U))) {
        ++rounded;
    }
    return static_cast<fp8_e4m3>(sign | rounded);
}

float from_fp8(fp8_e4m3 bits) noexcept {
    const auto mag = bits & 0x7fU;
    const auto sign = (std::uint32_t{bits} & 0x80U) << 24;
    std::uint32_t value;
    if (mag == 0x7fU) {
        value = 0x7fc00000U;
    } else if (mag < 8U) {
        value = std::bit_cast<std::uint32_t>(static_cast<float>(mag) * 0x1p-9f);
    } else {
        value = (mag << 20) + (120U << 23);
    }
    return std::bit_cast<float>(value | sign);
}

namespace detail {
namespace {

template<class T>
void copy(const void* src, void* dst, std::size_t count, float) noexcept {
    const auto* in = static_cast<const T*>(src);
    auto* out = static_cast<T*>(dst);
#ifdef _MSC_VER
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0; i < count; ++i) {
        std::memcpy(out + i, in + i, sizeof(T));
    }
}

template<class S, class D>
void convert(const void* src, void* dst, std::size_t count, float scale) noexcept {
    const auto* in = static_cast<const S*>(src);
    auto* out = static_cast<D*>(dst);
#ifdef _MSC_VER
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (std::is_same_v<D, bf16>) {
            out[i] = to_bf16(in[i]);
        } else if constexpr (std::is_same_v<S, bf16>) {
            out[i] = from_bf16(in[i]);
        } else if constexpr (std::is_same_v<D, fp8_e4m3>) {
            out[i] = to_fp8(in[i] / scale);
        } else {
            out[i] = from_fp8(in[i]) * scale;
        }
    }
}

} // namespace

kernel scalar_kernel(operation op) noexcept {
    switch (op) {
    case operation::copy8:       return copy<fp8_e4m3>;
    case operation::copy16:      return copy<bf16>;
    case operation::copy32:      return copy<float>;
    case operation::encode_bf16: return convert<float, bf16>;
    case operation::decode_bf16: return convert<bf16, float>;
    case operation::encode_fp8:  return convert<float, fp8_e4m3>;
    case operation::decode_fp8:  return convert<fp8_e4m3, float>;
    }
    return nullptr;
}

} // namespace detail
} // namespace ragged
