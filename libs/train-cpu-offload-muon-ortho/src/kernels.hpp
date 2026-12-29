#pragma once

#include <muon/muon.hpp>

namespace muon::detail {

inline constexpr std::size_t panel_cols = 96;
inline constexpr std::size_t panel_depth = 192;
inline constexpr std::size_t panel_alignment = 32;
inline constexpr std::size_t panel_size =
    panel_cols * panel_depth + panel_alignment / sizeof(float) - 1;

struct Product {
    std::size_t rows, cols, inner;
    const float* left;
    const float* right;
    float* output;
    // For a Gram product, both operands point at the same untransposed rows.
    bool gram;
};

void multiply(Backend backend, float* panel, const Product& product) noexcept;

#ifdef MUON_HAS_AVX2
void multiply_avx2(float* panel, const Product& product) noexcept;
#endif

} // namespace muon::detail
