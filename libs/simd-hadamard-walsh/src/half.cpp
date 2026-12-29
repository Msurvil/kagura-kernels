// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <bit>
#include <limits>

namespace shw {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct Fp16 {
    static float decode(std::uint16_t bits) noexcept {
        const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
        const auto exp = (bits >> 10) & 31u;
        const auto fraction = bits & 1023u;
        if (exp == 0) {
            const float x = static_cast<float>(fraction) * 0x1p-24f;
            return sign ? -x : x;
        }
        const auto exp32 = exp == 31 ? 255u : exp + 112u;
        return std::bit_cast<float>(sign | (exp32 << 23) | (fraction << 13));
    }

    static std::uint16_t encode(float x) noexcept {
        const auto bits = std::bit_cast<std::uint32_t>(x);
        const auto sign = (bits >> 16) & 0x8000u;
        const auto mag = bits & 0x7fffffffu;
        const auto exp = mag >> 23;
        if (exp >= 143) {
            return static_cast<std::uint16_t>(sign | (mag > 0x7f800000u ? 0x7e00u : 0x7c00u));
        }
        if (exp < 102) return static_cast<std::uint16_t>(sign);

        // For subnormals, include the implicit leading one and shift it
        // into the fraction. In both cases ties round to an even low bit.
        const bool subnormal = exp < 113;
        const auto mantissa = subnormal ? (mag & 0x7fffffu) | 0x800000u : mag - (112u << 23);
        const auto shift = subnormal ? 126u - exp : 13u;
        const auto bias = (1u << (shift - 1)) - 1u + ((mantissa >> shift) & 1u);
        return static_cast<std::uint16_t>(sign | ((mantissa + bias) >> shift));
    }
};

struct Bf16 {
    static float decode(std::uint16_t bits) noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    static std::uint16_t encode(float x) noexcept {
        const auto bits = std::bit_cast<std::uint32_t>(x);
        if ((bits & 0x7fffffffu) > 0x7f800000u) {
            return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
        }
        return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
};

// Keep the larger scratch frames out of the small-row call path.
template<class Format, std::size_t Capacity>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void convert_row(std::uint16_t* data, const std::uint8_t* signs, std::size_t n,
                 bool normalize, detail::Kernel* kernel) noexcept {
    alignas(32) float scratch[Capacity];
    std::size_t j = 0;
    do {
        scratch[j] = Format::decode(data[j]);
    } while (++j < n); // Validation guarantees at least one element.
    kernel(scratch, scratch, signs, 1, n, normalize);
    for (std::size_t i = 0; i < n; ++i) data[i] = Format::encode(scratch[i]);
}

template<class Format>
Status apply(std::uint16_t* data, const Signs* signs, std::size_t n, bool normalize,
             Backend backend) noexcept {
    const auto status = detail::validate(data, data, sizeof(*data), 1, n, signs);
    if (status != Status::Ok) return status;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return Status::UnsupportedBackend;
    const auto mask = signs ? signs->data() : nullptr;
    if (n <= 128) convert_row<Format, 128>(data, mask, n, normalize, kernel);
    else if (n <= 1024) convert_row<Format, 1024>(data, mask, n, normalize, kernel);
    else if (n <= 4096) convert_row<Format, 4096>(data, mask, n, normalize, kernel);
    else if (n <= 16384) convert_row<Format, 16384>(data, mask, n, normalize, kernel);
    else convert_row<Format, max_size>(data, mask, n, normalize, kernel);
    return Status::Ok;
}

} // namespace

Status fwht_fp16(std::uint16_t* data, std::size_t n, bool normalize, Backend backend) noexcept {
    return apply<Fp16>(data, nullptr, n, normalize, backend);
}

Status fwht_bf16(std::uint16_t* data, std::size_t n, bool normalize, Backend backend) noexcept {
    return apply<Bf16>(data, nullptr, n, normalize, backend);
}

Status randomized_hadamard_rotate_fp16(std::uint16_t* data, Signs signs, std::size_t n,
                                       Backend backend) noexcept {
    return apply<Fp16>(data, &signs, n, true, backend);
}

Status randomized_hadamard_rotate_bf16(std::uint16_t* data, Signs signs, std::size_t n,
                                       Backend backend) noexcept {
    return apply<Bf16>(data, &signs, n, true, backend);
}

} // namespace shw
