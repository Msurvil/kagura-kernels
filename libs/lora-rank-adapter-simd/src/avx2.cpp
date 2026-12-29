// SPDX-License-Identifier: MIT
#include "project_avx2.hpp"

namespace lora::detail {
namespace {

template<WeightType T>
inline __m128 load4(const Element<T>* p) noexcept {
    if constexpr (T == WeightType::FP32) {
        return _mm_loadu_ps(p);
    } else {
        const auto bits = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        if constexpr (T == WeightType::FP16)
            return _mm_cvtph_ps(bits);
        else
            return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(bits), 16));
    }
}

template<unsigned R, WeightType T, unsigned N>
void expand(const Element<T>* b, std::size_t rows, const float* scratch, float* y,
            const std::size_t* indices, float scale) noexcept {
    const float* src[N];
    float* out[N];
    for (unsigned t = 0; t < N; ++t) {
        src[t] = scratch + indices[t] * R;
        out[t] = y + indices[t] * rows;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        if constexpr (R == 4) {
            // Load exactly four elements, including on the final row of B.
            const auto w = load4<T>(b + row * R);
            for (unsigned t = 0; t < N; ++t)
                out[t][row] += scale * reduce(_mm_mul_ps(w, _mm_loadu_ps(src[t])));
        } else {
            __m256 acc[N]{};
            for (unsigned k = 0; k < R; k += 8) {
                const auto w = load8<T>(b + row * R + k);
                for (unsigned t = 0; t < N; ++t)
                    acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(src[t] + k), acc[t]);
            }
            for (unsigned t = 0; t < N; ++t) out[t][row] += scale * reduce(acc[t]);
        }
    }
}

template<WeightType T>
void apply(const LoraAdapterView& view, TokenGroup group, const float* x,
           float* y, float* scratch) noexcept {
    const auto* a = static_cast<const Element<T>*>(view.a.data());
    const auto* b = static_cast<const Element<T>*>(view.b.data());
    const float scale = view.scale();
    for_tiles(group, [&]<unsigned N>(const std::size_t* indices) {
        project_avx2<T, N>(a, view.rank, view.in_dim, x, scratch, indices);
        const auto run = [&]<unsigned R>() {
            expand<R, T, N>(b, view.out_dim, scratch, y, indices, scale);
        };
        switch (view.rank) {
        case 4:  return run.template operator()<4>();
        case 8:  return run.template operator()<8>();
        case 16: return run.template operator()<16>();
        case 32: return run.template operator()<32>();
        case 64: return run.template operator()<64>();
        }
    });
}

}  // namespace

void avx2(const LoraAdapterView& view, TokenGroup group, const float* x,
          float* y, float* scratch) noexcept {
    switch (view.a.type()) {
    case WeightType::FP32: return apply<WeightType::FP32>(view, group, x, y, scratch);
    case WeightType::FP16: return apply<WeightType::FP16>(view, group, x, y, scratch);
    case WeightType::BF16: return apply<WeightType::BF16>(view, group, x, y, scratch);
    }
}

}  // namespace lora::detail
