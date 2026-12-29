// SPDX-License-Identifier: MIT
#include "project_avx2.hpp"

void base_avx2(const float* w, const float* x, float* y, std::size_t dim, std::size_t m) {
    lora::detail::for_tiles({0, m, nullptr}, [&]<unsigned N>(const std::size_t* indices) {
        lora::detail::project_avx2<lora::WeightType::FP32, N>(w, dim, dim, x, y, indices);
    });
}
