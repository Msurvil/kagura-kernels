// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <cmath>
#include <limits>

namespace mla_fp8 {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

std::uint8_t encode(float x) noexcept {
    const unsigned bits = std::bit_cast<unsigned>(x);
    const unsigned sign = (bits >> 24) & 128u;
    const unsigned mag = bits & 0x7fffffffu;
    unsigned code;
    if (mag > 0x7f800000u) {
        code = 127;
    } else if (mag >= std::bit_cast<unsigned>(448.0f)) {
        code = 126;
    } else if (mag < std::bit_cast<unsigned>(0x1p-6f)) {
        // Subnormal spacing is 2^-9, including the transition to code 8.
        const float scaled = std::bit_cast<float>(mag) * 512.0f;
        code = static_cast<unsigned>(scaled);
        const float fraction = scaled - static_cast<float>(code);
        if (fraction > 0.5f || (fraction == 0.5f && (code & 1u))) ++code;
    } else {
        // Drop 20 mantissa bits. For an exact tie, add the retained low bit.
        code = ((mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20) - (120u << 3);
    }
    return static_cast<std::uint8_t>(sign | code);
}

float decode(std::uint8_t code) noexcept { return detail::from_e4m3(code); }

namespace {
void pack_rows(int tokens, int width, int block, const float* src,
               std::uint8_t* dst, float* scales) {
    const int stride = std::min(width, block);
    for (int base = 0; base < tokens * width; base += stride) {
        float peak = 0;
        for (int i = base; i < base + stride; ++i) {
            detail::require(std::isfinite(src[i]));
            peak = std::max(peak, std::abs(src[i]));
        }
        float scale = peak == 0 ? 1.0f :
            std::max(peak / 448.0f, std::numeric_limits<float>::denorm_min());
        if (!std::isfinite(448.0f * scale)) scale = std::nextafter(scale, 0.0f);
        *scales++ = scale;
        for (int i = base; i < base + stride; ++i)
            dst[i] = encode(src[i] / scale);
    }
}
} // namespace

void pack_kv(int tokens, int block, Fp32KV in, PackedStorage out) {
    detail::require(valid(Metadata{tokens, 0}) && detail::valid_block(block) &&
                    in.c_kv && in.k_pe && out.c_kv && out.k_pe && out.c_scales && out.k_scales);
    pack_rows(tokens, d_c, block, in.c_kv, out.c_kv, out.c_scales);
    pack_rows(tokens, d_rope, block, in.k_pe, out.k_pe, out.k_scales);
}

void unpack_kv(int tokens, int block, PackedKV in, float* c_kv, float* k_pe) {
    detail::require(valid(Metadata{tokens, 0}) && detail::valid_block(block) &&
                    c_kv && k_pe && in.c_kv && in.k_pe && in.c_scales && in.k_scales);
    for (int t = 0; t < tokens; ++t) {
        detail::unpack_row(in.c_kv, in.c_scales, d_c, block, t, c_kv + t * d_c);
        detail::unpack_row(in.k_pe, in.k_scales, d_rope, block, t, k_pe + t * d_rope);
    }
}
} // namespace mla_fp8
