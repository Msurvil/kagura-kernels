#include "kernels.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>

namespace ortho {

Matrix::Matrix(std::size_t rows, std::size_t cols) : rows_(rows), cols_(cols) {
    if (rows > data_.max_size() || cols > data_.max_size() ||
        (cols && rows > data_.max_size() / cols)) {
        throw std::length_error("matrix dimensions too large");
    }
    data_.resize(rows * cols);
}

void detail::check_finite(const Matrix& matrix) {
    for (const double value : matrix.data()) {
        if (!std::isfinite(value)) throw std::invalid_argument("expected finite matrix entries");
    }
}

namespace {
std::size_t read_size(std::istream& input) {
    std::string token;
    if (!(input >> token)) throw std::invalid_argument("missing matrix dimensions");
    std::size_t value;
    const char* end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument("invalid matrix dimension");
    }
    return value;
}
} // namespace

Matrix read_matrix(std::istream& input) {
    const auto rows = read_size(input);
    const auto cols = read_size(input);
    Matrix matrix(rows, cols);
    for (double& value : matrix.data()) {
        if (!(input >> value) || !std::isfinite(value)) {
            throw std::invalid_argument("missing or invalid matrix entry");
        }
    }
    input >> std::ws;
    if (!input.eof() || input.bad()) throw std::invalid_argument("unexpected trailing matrix data");
    return matrix;
}

void write_matrix(std::ostream& output, const Matrix& matrix) {
    detail::check_finite(matrix);
    const auto flags = output.flags();
    const auto precision = output.precision();
    output << std::dec << std::noshowpos << std::defaultfloat
           << std::setprecision(std::numeric_limits<double>::max_digits10)
           << matrix.rows() << ' ' << matrix.cols() << '\n';
    if (matrix.cols()) {
        for (std::size_t i = 0; i < matrix.rows(); ++i) {
            for (std::size_t j = 0; j < matrix.cols(); ++j) {
                if (j) output << ' ';
                output << matrix(i, j);
            }
            output << '\n';
        }
    }
    output.flags(flags);
    output.precision(precision);
    if (!output) throw std::runtime_error("failed to write matrix");
}

} // namespace ortho
