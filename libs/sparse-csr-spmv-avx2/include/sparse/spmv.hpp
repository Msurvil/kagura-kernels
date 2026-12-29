// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace sparse {

// Offsets count entries (whole blocks for BSR). Blocks are row-major.
// Construction validates the full structure once. Subsequent access is read-only.
template<std::size_t Block>
class CompressedRows {
    static_assert(Block == 1 || Block == 4);

public:
    CompressedRows(std::size_t rows, std::size_t cols,
                   std::vector<std::size_t> row_ptr,
                   std::vector<std::int32_t> col_idx, std::vector<float> values,
                   bool require_sorted = true);
    CompressedRows(const CompressedRows&) = default;
    CompressedRows(CompressedRows&& other) noexcept;
    CompressedRows& operator=(CompressedRows other) noexcept;

    // Sorted means strictly increasing within each (block) row.
    [[nodiscard]] static bool valid_structure(
        std::size_t rows, std::size_t cols, std::span<const std::size_t> row_ptr,
        std::span<const std::int32_t> col_idx, std::span<const float> values,
        bool require_sorted = true) noexcept;

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] std::span<const std::size_t> row_ptr() const noexcept {
        // Moving leaves a valid 0-by-0 matrix without allocating a new vector.
        static constexpr std::size_t empty[] = {0};
        if (row_ptr_.empty()) return empty;
        return row_ptr_;
    }
    [[nodiscard]] std::span<const std::int32_t> col_idx() const noexcept { return col_idx_; }
    [[nodiscard]] std::span<const float> values() const noexcept { return values_; }

private:
    void swap(CompressedRows& other) noexcept;
    std::size_t rows_, cols_;
    std::vector<std::size_t> row_ptr_;
    std::vector<std::int32_t> col_idx_;
    std::vector<float> values_;
};

using Csr = CompressedRows<1>;
using Bsr4x4 = CompressedRows<4>;

// Dense matrices for conversion are contiguous, row-major, and unpadded.
[[nodiscard]] Csr dense_to_csr(std::size_t rows, std::size_t cols, std::span<const float> dense);
[[nodiscard]] Bsr4x4 dense_to_bsr4x4(std::size_t rows, std::size_t cols, std::span<const float> dense);
[[nodiscard]] Bsr4x4 csr_to_bsr4x4(const Csr& matrix);
[[nodiscard]] std::vector<float> to_dense(const Csr& matrix);
[[nodiscard]] std::vector<float> to_dense(const Bsr4x4& matrix);

enum class Backend { Auto, Scalar, AVX2 };
[[nodiscard]] bool avx2_available() noexcept;

// Y = alpha * A * X + beta * Y. Provide exact, non-overlapping X and Y
// spans. No allocation on valid calls. Backend::AVX2 requires AVX2 and FMA.
void spmv_csr_f32(const Csr& matrix, std::span<const float> x, std::span<float> y,
                  float alpha = 1, float beta = 0, Backend backend = Backend::Auto);
void spmv_bsr4x4_f32(const Bsr4x4& matrix, std::span<const float> x, std::span<float> y,
                     float alpha = 1, float beta = 0, Backend backend = Backend::Auto);

// M contiguous vectors per operand, X[m * cols + j], Y[m * rows + i].
void spmm_bsr4x4_f32(const Bsr4x4& matrix, std::size_t m, std::span<const float> x,
                     std::span<float> y, float alpha = 1, float beta = 0,
                     Backend backend = Backend::Auto);

} // namespace sparse
