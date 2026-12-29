// SPDX-License-Identifier: MIT
#pragma once

#include <lora_rank_adapter_simd/lora.hpp>

#include <bit>
#include <type_traits>

namespace lora::detail {

// end is also the sentinel in the linked lists. A null link array selects
// consecutive tokens, so the homogeneous path needs no grouping storage.
struct TokenGroup {
    std::size_t first;
    std::size_t end;
    const std::size_t* next;
};

using Kernel = void (*)(const LoraAdapterView&, TokenGroup, const float*, float*, float*) noexcept;
void scalar(const LoraAdapterView&, TokenGroup, const float*, float*, float*) noexcept;
#ifdef LORA_COMPILED_AVX2
void avx2(const LoraAdapterView&, TokenGroup, const float*, float*, float*) noexcept;
#endif

template<WeightType T>
using Element = std::conditional_t<T == WeightType::FP32, float, std::uint16_t>;

template<WeightType T>
inline float decode(Element<T> value) noexcept {
    if constexpr (T == WeightType::FP32) {
        return value;
    } else if constexpr (T == WeightType::BF16) {
        return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
    } else {
        const std::uint32_t sign = (value & 0x8000u) << 16;
        const std::uint32_t exponent = (value >> 10) & 31u;
        const std::uint32_t fraction = value & 1023u;
        if (exponent == 0) {
            const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
            return sign ? -magnitude : magnitude;
        }
        const auto biased = exponent == 31u ? 255u : exponent + 112u;
        return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
    }
}

// Fetch each group in tiles, with no padding or duplicated work at the end.
template<class Apply>
inline void for_tiles(TokenGroup group, Apply apply) noexcept {
    auto i = group.first;
    while (i != group.end) {
        std::size_t indices[4];
        unsigned n = 0;
        do {
            indices[n++] = i;
            i = group.next ? group.next[i] : i + 1;
        } while (n < 4 && i != group.end);
        if (n == 4) {
            apply.template operator()<4>(indices);
        } else {
            if (n >= 2) apply.template operator()<2>(indices);
            if (n & 1u) apply.template operator()<1>(indices + n - 1);
        }
    }
}

}  // namespace lora::detail
