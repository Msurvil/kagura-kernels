// SPDX-License-Identifier: MIT
#include "kernels.hpp"

namespace lora::detail {
namespace {

template<WeightType T, unsigned N>
void project(const Element<T>* matrix, std::size_t rows, std::size_t cols,
             const float* src, float* dst, const std::size_t* indices,
             float scale, bool add) noexcept {
    for (std::size_t row = 0; row < rows; ++row) {
        float sums[N]{};
        for (std::size_t col = 0; col < cols; ++col) {
            const float w = decode<T>(matrix[row * cols + col]);
            for (unsigned i = 0; i < N; ++i)
                sums[i] += w * src[indices[i] * cols + col];
        }
        for (unsigned i = 0; i < N; ++i) {
            auto& value = dst[indices[i] * rows + row];
            if (add) value += scale * sums[i];
            else value = sums[i];
        }
    }
}

template<WeightType T>
void apply(const LoraAdapterView& view, TokenGroup group, const float* x,
           float* y, float* scratch) noexcept {
    const auto* a = static_cast<const Element<T>*>(view.a.data());
    const auto* b = static_cast<const Element<T>*>(view.b.data());
    for_tiles(group, [&]<unsigned N>(const std::size_t* indices) {
        project<T, N>(a, view.rank, view.in_dim, x, scratch, indices, 1.0f, false);
        project<T, N>(b, view.out_dim, view.rank, scratch, y, indices, view.scale(), true);
    });
}

}  // namespace

void scalar(const LoraAdapterView& view, TokenGroup group, const float* x,
            float* y, float* scratch) noexcept {
    switch (view.a.type()) {
    case WeightType::FP32: return apply<WeightType::FP32>(view, group, x, y, scratch);
    case WeightType::FP16: return apply<WeightType::FP16>(view, group, x, y, scratch);
    case WeightType::BF16: return apply<WeightType::BF16>(view, group, x, y, scratch);
    }
}

}  // namespace lora::detail
