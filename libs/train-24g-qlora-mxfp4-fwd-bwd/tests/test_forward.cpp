#include "support.hpp"

using namespace qlora;

template<Adapter T>
void verify(Shape d, Compute<T> alpha) {
    test::Fixture<T> f(d);
    Plan<T> plan(d, alpha);
    Workspace<Compute<T>> space(f.scratch);
    plan.forward(f.weights(), f.x, f.y, space);
    const auto [n, k, r, batch] = d;
    for (std::size_t s = 0; s < batch; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
            double expected = 0;
            for (std::size_t j = 0; j < k; ++j) {
                double correction = 0;
                for (std::size_t q = 0; q < r; ++q)
                    correction += test::widen(f.b[i * r + q]) * test::widen(f.a[q * k + j]);
                expected += f.x[s * k + j] * (f.entry(i, j) + alpha * correction / double(r));
            }
            test::near(f.y[s * n + i], expected, std::same_as<T, double> ? 2e-13 : 1e-5);
        }
    }
}

int main() {
    for (auto d : {Shape{1, 1, 1, 1}, Shape{7, 96, 16, 3}, Shape{4, 45, 9, 10}}) {
        for (int alpha : {-7, 0, 2}) {
            verify<float>(d, static_cast<float>(alpha));
            verify<BFloat16>(d, static_cast<float>(alpha));
            verify<double>(d, alpha);
        }
    }
    // The last byte's unused nibble would overflow if decoded at this scale.
    test::Fixture<float> f({1, 33, 1, 1});
    f.base[0].data.fill(0);
    f.base[1].scale = 254;
    f.base[1].data.fill(0xff);
    f.base[1].data[0] = 0xf1;
    f.x[32] = 1;
    f.dy[0] = 1;
    f.run(Plan<float>(f.shape, 0));
    CHECK(f.y[0] == 0x1p126f && f.dx[32] == 0x1p126f);
    f.base[0].scale = 255;
    f.run(Plan<float>(f.shape, 1));
    CHECK(std::isnan(f.y[0]) && std::isnan(f.dx[0]));
    CHECK(std::isfinite(f.dx[32]));
}
