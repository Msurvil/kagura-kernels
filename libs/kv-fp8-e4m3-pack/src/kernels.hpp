// SPDX-License-Identifier: MIT
#pragma once

#include "kv_fp8/kv_fp8.hpp"

namespace kv_fp8::detail {

inline float block_scale(float finite_max) noexcept {
    if (finite_max == 0.0f) return 1.0f;
    const float scale = finite_max / 448.0f;
    return scale == 0.0f ? std::numeric_limits<float>::denorm_min() : scale;
}

// A reduction may encounter multiple NaN payloads. Make the result deterministic.
inline float canonical_score(float value) noexcept {
    return value != value ? std::bit_cast<float>(0x7fc00000u) : value;
}

#if KV_FP8_HAS_AVX2
float pack_avx2(const float* input, std::uint8_t* output, std::size_t count) noexcept;
void unpack_avx2(const std::uint8_t* input, float scale, float* output,
                 std::size_t count) noexcept;
float dot_avx2(const float* query, const std::uint8_t* key, float scale,
               std::size_t count) noexcept;
#endif

} // namespace kv_fp8::detail
