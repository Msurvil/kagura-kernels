#include "support.hpp"

#include <bit>

using namespace test;

void equal_bits(double a, double b) {
    CHECK(std::isfinite(a));
    if (std::bit_cast<std::uint64_t>(a) != std::bit_cast<std::uint64_t>(b)) {
        std::fprintf(stderr, "bitwise mismatch %.17g vs %.17g\n", a, b);
        std::exit(1);
    }
}

void equal_bits(const Values& a, const Values& b) {
    CHECK(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) equal_bits(a[i], b[i]);
}

int main() {
    const auto reference = dora::Backend::scalar;
    const auto other = dora::avx2_available() ? dora::Backend::avx2 : dora::Backend::automatic;
    for (auto n : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 15U, 32U, 37U, 129U, 512U}) {
        Model a(n, 19, 5);
        Model b = a;
        Values left(a.base.size()), right(a.base.size());
        dora::effective_weights(a.weights(), left, reference);
        dora::effective_weights(b.weights(), right, other);
        equal_bits(left, right);
        a.project(reference);
        b.project(other);
        equal_bits(a.y, b.y);
        for (auto mode : {dora::NormGradient::exact, dora::NormGradient::stop}) {
            a.differentiate(mode, reference);
            b.differentiate(mode, other);
            equal_bits(a.dm, b.dm);
            equal_bits(a.da, b.da);
            equal_bits(a.db, b.db);
            equal_bits(a.dx, b.dx);
            b.differentiate(mode);
            equal_bits(a.db, b.db);
            equal_bits(a.dx, b.dx);
        }
    }

    for (std::size_t k = 1; k <= 64; ++k) {
        for (auto n : {k, k + 1, 2 * k + 7, k + 512}) {
            Distribution data(n, k, 500.0);
            const dora::LossOptions options{0.75, 1.2, 0.4};
            auto expected = data.evaluate(options, reference);
            const auto gradient = data.gradient;
            for (auto backend : {other, dora::Backend::automatic}) {
                const auto result = data.evaluate(options, backend);
                equal_bits(expected.total, result.total);
                equal_bits(expected.kl, result.kl);
                equal_bits(expected.jsd, result.jsd);
                equal_bits(gradient, data.gradient);
            }
        }
    }
}
