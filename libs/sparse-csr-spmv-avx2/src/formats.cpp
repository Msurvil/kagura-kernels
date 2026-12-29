// SPDX-License-Identifier: MIT
#include "sparse/spmv.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sparse {
namespace {

constexpr auto max_dim = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

constexpr std::size_t blocks(std::size_t n) noexcept {
    return (n + 3) / 4;
}

std::size_t dense_size(std::size_t rows, std::size_t cols) {
    if (rows > max_dim || cols > max_dim ||
        (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols)) {
        throw std::length_error("Matrix dimensions exceed supported range");
    }
    return rows * cols;
}

} // namespace

template<std::size_t Block>
bool CompressedRows<Block>::valid_structure(
    std::size_t rows, std::size_t cols, std::span<const std::size_t> ptr,
    std::span<const std::int32_t> idx, std::span<const float> val, bool require_sorted) noexcept {
    if (rows > max_dim || cols > max_dim) return false;
    const auto nr = (rows + Block - 1) / Block;
    const auto nc = (cols + Block - 1) / Block;
    constexpr auto area = Block * Block;
    if (ptr.size() != nr + 1 || ptr.front() != 0 || ptr.back() != idx.size() ||
        val.size() % area != 0 || val.size() / area != idx.size()) {
        return false;
    }
    for (std::size_t r = 0; r < nr; ++r) {
        if (ptr[r] > ptr[r + 1] || ptr[r + 1] > idx.size()) return false;
        for (auto p = ptr[r]; p < ptr[r + 1]; ++p) {
            if (idx[p] < 0 || static_cast<std::size_t>(idx[p]) >= nc ||
                (require_sorted && p > ptr[r] && idx[p - 1] >= idx[p])) {
                return false;
            }
            if constexpr (Block == 4) {
                const auto col = static_cast<std::size_t>(idx[p]) * 4;
                if (4 * r + 4 <= rows && col + 4 <= cols) continue;
                for (std::size_t k = 0; k < area; ++k) {
                    if ((4 * r + k / 4 >= rows || col + k % 4 >= cols) && val[p * area + k] != 0) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

template<std::size_t Block>
CompressedRows<Block>::CompressedRows(
    std::size_t rows, std::size_t cols, std::vector<std::size_t> ptr,
    std::vector<std::int32_t> idx, std::vector<float> val, bool require_sorted)
    : rows_(rows), cols_(cols), row_ptr_(std::move(ptr)), col_idx_(std::move(idx)),
      values_(std::move(val)) {
    if (!valid_structure(rows_, cols_, row_ptr_, col_idx_, values_, require_sorted)) {
        throw std::invalid_argument("Invalid compressed row structure");
    }
}

template<std::size_t Block>
void CompressedRows<Block>::swap(CompressedRows& other) noexcept {
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
    row_ptr_.swap(other.row_ptr_);
    col_idx_.swap(other.col_idx_);
    values_.swap(other.values_);
}

template<std::size_t Block>
CompressedRows<Block>::CompressedRows(CompressedRows&& other) noexcept : rows_(0), cols_(0) {
    swap(other);
}

template<std::size_t Block>
CompressedRows<Block>& CompressedRows<Block>::operator=(CompressedRows other) noexcept {
    swap(other);
    return *this;
}

template class CompressedRows<1>;
template class CompressedRows<4>;

Csr dense_to_csr(std::size_t rows, std::size_t cols, std::span<const float> dense) {
    if (dense_size(rows, cols) != dense.size()) {
        throw std::invalid_argument("Incorrect dense matrix length");
    }
    std::vector<std::size_t> ptr(rows + 1);
    std::vector<std::int32_t> idx;
    std::vector<float> val;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const auto v = dense[r * cols + c];
            if (v != 0) {
                idx.push_back(static_cast<std::int32_t>(c));
                val.push_back(v);
            }
        }
        ptr[r + 1] = idx.size();
    }
    return {rows, cols, std::move(ptr), std::move(idx), std::move(val)};
}

Bsr4x4 csr_to_bsr4x4(const Csr& matrix) {
    struct Entry {
        std::int32_t column;
        std::uint32_t offset;
        float value;
    };
    std::vector<Entry> entries;
    std::vector<std::size_t> ptr(blocks(matrix.rows()) + 1);
    std::vector<std::int32_t> idx;
    std::vector<float> val;
    const auto src = matrix.row_ptr();
    // Sort only four rows at a time. Stable order also handles repeated CSR entries.
    for (std::size_t r = 0; r < matrix.rows(); r += 4) {
        entries.clear();
        for (auto i = r; i < std::min(r + 4, matrix.rows()); ++i) {
            for (auto p = src[i]; p < src[i + 1]; ++p) {
                const auto c = matrix.col_idx()[p];
                const auto offset = 4 * static_cast<std::uint32_t>(i - r) + static_cast<std::uint32_t>(c % 4);
                entries.push_back({c / 4, offset, matrix.values()[p]});
            }
        }
        std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return a.column < b.column;
        });
        std::int32_t last = -1;
        for (const auto& entry : entries) {
            if (entry.column != last) {
                last = entry.column;
                idx.push_back(last);
                val.resize(val.size() + 16, 0.0f);
            }
            val[val.size() - 16 + entry.offset] += entry.value;
        }
        ptr[r / 4 + 1] = idx.size();
    }
    return {matrix.rows(), matrix.cols(), std::move(ptr), std::move(idx), std::move(val)};
}

Bsr4x4 dense_to_bsr4x4(std::size_t rows, std::size_t cols, std::span<const float> dense) {
    if (dense_size(rows, cols) != dense.size()) {
        throw std::invalid_argument("Incorrect dense matrix length");
    }
    std::vector<std::size_t> ptr(blocks(rows) + 1);
    std::vector<std::int32_t> idx;
    std::vector<float> val;
    for (std::size_t r = 0; r < rows; r += 4) {
        for (std::size_t c = 0; c < cols; c += 4) {
            std::array<float, 16> block{};
            bool present = false;
            for (std::size_t i = 0; i < 4 && r + i < rows; ++i) {
                for (std::size_t j = 0; j < 4 && c + j < cols; ++j) {
                    const auto v = dense[(r + i) * cols + c + j];
                    block[4 * i + j] = v;
                    present |= v != 0;
                }
            }
            if (present) {
                idx.push_back(static_cast<std::int32_t>(c / 4));
                val.insert(val.end(), block.begin(), block.end());
            }
        }
        ptr[r / 4 + 1] = idx.size();
    }
    return {rows, cols, std::move(ptr), std::move(idx), std::move(val)};
}

std::vector<float> to_dense(const Csr& matrix) {
    std::vector<float> result(dense_size(matrix.rows(), matrix.cols()));
    for (std::size_t r = 0; r < matrix.rows(); ++r) {
        for (auto p = matrix.row_ptr()[r]; p < matrix.row_ptr()[r + 1]; ++p) {
            const auto c = static_cast<std::size_t>(matrix.col_idx()[p]);
            result[r * matrix.cols() + c] += matrix.values()[p];
        }
    }
    return result;
}

std::vector<float> to_dense(const Bsr4x4& matrix) {
    std::vector<float> result(dense_size(matrix.rows(), matrix.cols()));
    for (std::size_t r = 0; r < matrix.rows(); r += 4) {
        for (auto p = matrix.row_ptr()[r / 4]; p < matrix.row_ptr()[r / 4 + 1]; ++p) {
            const auto c = static_cast<std::size_t>(matrix.col_idx()[p]) * 4;
            for (std::size_t i = 0; i < 4 && r + i < matrix.rows(); ++i) {
                for (std::size_t j = 0; j < 4 && c + j < matrix.cols(); ++j) {
                    result[(r + i) * matrix.cols() + c + j] += matrix.values()[16 * p + 4 * i + j];
                }
            }
        }
    }
    return result;
}

} // namespace sparse
