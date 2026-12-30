#pragma once

#include "kernels.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lora::detail {

inline size_t product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::length_error("matrix size overflow");
    return a * b;
}

// Rows hold the columns of the input, then the reflectors and strict upper R.
struct ThinQR {
    size_t width;
    std::vector<double> packed, diagonal;
    ThinQR(size_t dimension, size_t count)
        : width(dimension), packed(product(dimension, count)), diagonal(std::min(dimension, count)) {}
    void factor(const Kernels<double>& ops);
    void expand(double* x, const Kernels<double>& ops) const;
    double entry(size_t col, size_t row) const {
        return row == col ? diagonal[row] : packed[col * width + row];
    }
};

// Both paths take a tall matrix. The returned singular vectors are stored by
// component, so lifting them through the two linear QR factors needs no GEMM.
class Svd {
public:
    Svd(size_t height, size_t width, size_t rank, const Options& options, Backend backend);
    std::vector<double> matrix, left, right, sigma;
    Report factor();
    size_t bytes() const noexcept;

private:
    const Kernels<double>& ops;
    const size_t m, n, r, block, extent;
    const Options options;
    std::vector<double> basis, sample, projection;
    std::vector<double> d, e, ut, vt, column, scratch;

    void orthogonalize(double* data, size_t width, size_t first);
    void project();
    void bidiagonalize(double* x, size_t height, size_t width);
    void diagonalize(size_t width);
    void extract(double* x, size_t height, size_t width, double* u, double* v);
};

} // namespace lora::detail
