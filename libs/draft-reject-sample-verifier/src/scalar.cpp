#include "detail.hpp"

namespace draft_reject::detail {
namespace {

template<bool residual>
double prefix(const double* p, const double* q, double* cdf, std::size_t n) noexcept {
    double base = 0.0;
    std::size_t i = 0;
    // Pairwise local sums keep the same rounding points as the packed scan.
    for (; i + 4 <= n; i += 4) {
        const double a = weight<residual>(p, q, i);
        const double b = weight<residual>(p, q, i + 1);
        const double c = weight<residual>(p, q, i + 2);
        const double d = weight<residual>(p, q, i + 3);
        const double ab = a + b;
        cdf[i] = base + a;
        cdf[i + 1] = base + ab;
        cdf[i + 2] = base + (ab + c);
        base += ab + (c + d);
        cdf[i + 3] = base;
    }
    for (; i < n; ++i) {
        base += weight<residual>(p, q, i);
        cdf[i] = base;
    }
    return base;
}

} // namespace

double prefix_scalar(const double* p, const double* q, double* cdf, std::size_t n) noexcept {
    return q ? prefix<true>(p, q, cdf, n) : prefix<false>(p, q, cdf, n);
}

} // namespace draft_reject::detail
