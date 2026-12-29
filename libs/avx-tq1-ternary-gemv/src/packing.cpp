// SPDX-License-Identifier: MIT
#include <tq1/tq1.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace tq1 {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

std::uint16_t float_to_fp16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto mag = bits & 0x7fffffffu;
    if (mag >= 0x7f800000u)
        return static_cast<std::uint16_t>(sign | (mag == 0x7f800000u ? 0x7c00u : 0x7e00u));
    if (mag >= 0x47800000u) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (mag <= 0x33000000u) return static_cast<std::uint16_t>(sign);

    // Rebase the exponent for normals. For subnormals shift the implicit
    // leading bit into the fraction. Round to nearest with ties to even.
    const bool subnormal = mag < 0x38800000u;
    const auto shift = subnormal ? 126u - (mag >> 23) : 13u;
    const auto significand = subnormal ? (mag & 0x7fffffu) | 0x800000u : mag - 0x38000000u;
    const auto bias = (1u << (shift - 1)) - 1u + ((significand >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | ((significand + bias) >> shift));
}

namespace {
// Consecutive bytes describe adjacent lanes. Five planes of 32 and 16
// trits, then four planes of four trits, fill a block without overreads.
template<int Lanes, int Planes>
void pack_planes(const std::int8_t* src, std::uint8_t* dst) noexcept {
    for (int i = 0; i < Lanes; ++i) {
        int code = 0;
        for (int j = Planes - 1; j >= 0; --j)
            code = 3 * code + (src[j * Lanes + i] + 1);
        dst[i] = static_cast<std::uint8_t>(code);
    }
}

template<int Lanes, int Planes>
void unpack_planes(const std::uint8_t* src, std::int8_t* dst) noexcept {
    for (int i = 0; i < Lanes; ++i) {
        int code = src[i];
        for (int j = 0; j < Planes; ++j) {
            dst[j * Lanes + i] = static_cast<std::int8_t>(code % 3 - 1);
            code /= 3;
        }
    }
}
}  // namespace

void pack_tq1(const std::int8_t* trits, BlockTQ1& dst, float scale) noexcept {
    pack_planes<32, 5>(trits, dst.qs);
    pack_planes<16, 5>(trits + 160, dst.qs + 32);
    pack_planes<4, 4>(trits + 240, dst.qs + 48);
    dst.d = float_to_fp16(scale);
}

void unpack_tq1(const BlockTQ1& src, std::int8_t* trits) noexcept {
    unpack_planes<32, 5>(src.qs, trits);
    unpack_planes<16, 5>(src.qs + 32, trits + 160);
    unpack_planes<4, 4>(src.qs + 48, trits + 240);
}

void quantize_fp32_to_tq1(const float* src, BlockTQ1* dst, std::size_t blocks) noexcept {
    for (std::size_t b = 0; b < blocks; ++b, src += block_size) {
        double sum = 0;
        for (std::size_t i = 0; i < block_size; ++i) sum += std::abs(src[i]);
        const double mean = sum / block_size;
        // A pair of comparisons implements rounding away from zero at
        // +/-mean/2. Round the threshold upward to the next input value.
        float threshold = static_cast<float>(mean * 0.5);
        if (threshold < mean * 0.5)
            threshold = std::nextafter(threshold, std::numeric_limits<float>::infinity());
        std::int8_t trits[block_size];
        for (std::size_t i = 0; i < block_size; ++i)
            trits[i] = static_cast<std::int8_t>((src[i] >= threshold) - (src[i] <= -threshold));
        pack_tq1(trits, dst[b], static_cast<float>(std::min(mean, 65504.0)));
    }
}

void dequantize_tq1_to_fp32(const BlockTQ1* src, float* dst, std::size_t blocks) noexcept {
    for (std::size_t b = 0; b < blocks; ++b, dst += block_size) {
        std::int8_t trits[block_size];
        unpack_tq1(src[b], trits);
        const float d = fp16_to_float(src[b].d);
        for (std::size_t i = 0; i < block_size; ++i)
            dst[i] = trits[i] == 0 ? 0.0f : (trits[i] > 0 ? d : -d);
    }
}

}  // namespace tq1
