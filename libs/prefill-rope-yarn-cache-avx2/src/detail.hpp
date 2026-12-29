#pragma once

#include <rope/rope.hpp>

#include <cmath>

namespace rope::detail {

inline std::size_t position(const Batch& batch, std::size_t t) noexcept {
    return batch.position_ids.empty() ? batch.first_position + t : batch.position_ids[t];
}

// Keep the portable and AVX2 instantiations local to their translation units.
template<class T, class Kernel>
static void for_heads(const Cache& cache, const Batch& batch, const T* src, T* dst,
                      Kernel kernel) {
    const auto dim = cache.config().head_dim;
    for (std::size_t t = 0; t < batch.tokens; ++t) {
        const Row row = cache.row(position(batch, t));
        for (std::size_t h = 0; h < batch.num_heads; ++h) {
            kernel(src, dst, row);
            src += dim;
            dst += dim;
        }
    }
}

template<bool Split, class T>
static void scalar_pairs(const T* src, T* dst, Row row, std::size_t begin) {
    const auto pairs = row.cos.size();
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (auto i = begin; i < pairs; ++i) {
        const auto a = Split ? i : 2 * i;
        const auto b = Split ? i + pairs : a + 1;
        const float x = static_cast<float>(src[a]);
        const float y = static_cast<float>(src[b]);
        const float c = row.cos[i];
        const float s = row.sin[i];
        dst[a] = static_cast<T>(std::fma(x, c, -(y * s)));
        dst[b] = static_cast<T>(std::fma(y, c, x * s));
    }
}

#if defined(ROPE_HAS_AVX2)
void native_rotate(const Cache&, const Batch&, const float*, float*, bool vectorize);
void native_rotate(const Cache&, const Batch&, const BFloat16*, BFloat16*, bool vectorize);
#endif

} // namespace rope::detail
