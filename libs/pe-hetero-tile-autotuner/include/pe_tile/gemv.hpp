#pragma once

#include <cstddef>

namespace pe_tile {

// Dense row-major A[rows][cols], x[cols], distinct output y[rows] = A*x.
// No alignment or vector-width padding is required.
using GemvKernel = void (*)(const float* a, const float* x, float* y,
                            std::size_t rows, std::size_t cols) noexcept;

void gemv_scalar(const float* a, const float* x, float* y,
                 std::size_t rows, std::size_t cols) noexcept;

// Resolve once per worker. Falls back to gemv_scalar without AVX2 and FMA.
[[nodiscard]] GemvKernel select_gemv() noexcept;

} // namespace pe_tile
