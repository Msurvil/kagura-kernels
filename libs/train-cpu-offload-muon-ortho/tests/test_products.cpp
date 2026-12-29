#include "support.hpp"

#include <array>
#include <limits>

using namespace test;

namespace {

void products(size_t m, size_t n, size_t k, muon::Backend backend) {
    muon::Workspace work(m, n, backend);
    const auto a = random_buffer(m * k, 19);
    const auto b = random_buffer(k * n, 78);
    constexpr float guard = -9977.5f;
    Buffer storage(m * n + 2, guard);
    auto output = std::span(storage).subspan(1, m * n);
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    work.gemm(a, b, output, k);
    check(storage.front() == guard && storage.back() == guard, "GEMM overrun");
    std::vector<double> expected(m * n);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t t = 0; t < k; ++t) {
                expected[i * n + j] += static_cast<double>(a[i * k + t]) * b[t * n + j];
            }
        }
    }
    close(output, expected, 1.0e-6);

    const auto x = random_buffer(m * n, 93);
    const size_t side = std::min(m, n);
    auto gram = std::span(storage).subspan(1, side * side);
    std::fill(storage.begin(), storage.end(), guard);
    work.gram(x, gram);
    check(storage.front() == guard && storage[side * side + 1] == guard, "Gram overrun");
    expected.assign(side * side, 0.0);
    for (size_t i = 0; i < side; ++i) {
        for (size_t j = 0; j < side; ++j) {
            check(gram[i * side + j] == gram[j * side + i], "asymmetric Gram");
            for (size_t t = 0; t < std::max(m, n); ++t) {
                const double u = x[m <= n ? i * n + t : t * n + i];
                const double v = x[m <= n ? j * n + t : t * n + j];
                expected[i * side + j] += u * v;
            }
        }
    }
    close(gram, expected, 1.0e-6);
}

} // namespace

int main() {
    using Shape = std::array<size_t, 3>;
    for (auto backend : backends) {
        for (auto [m, n, k] : {Shape{1, 1, 1}, Shape{1, 17, 3}, Shape{9, 1, 193},
                               Shape{5, 15, 7}, Shape{6, 16, 8}, Shape{7, 17, 191},
                               Shape{95, 96, 192}, Shape{97, 209, 197},
                               Shape{203, 101, 385}, Shape{113, 113, 31}}) {
            products(m, n, k, backend);
        }
    }
}
