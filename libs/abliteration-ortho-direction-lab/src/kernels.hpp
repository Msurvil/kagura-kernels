#pragma once

#include "ortho/ortho.hpp"

namespace ortho::detail {

using Row = std::span<const double>;

struct Kernels {
    double (*dot)(Row, Row);
    void (*axpy)(std::span<double>, Row, double);
};

#ifdef ORTHO_HAS_AVX2
double dot_avx2(Row x, Row y);
void axpy_avx2(std::span<double> y, Row x, double scale);
#endif

Kernels kernels(Backend backend);
void check_finite(const Matrix& matrix);

} // namespace ortho::detail
