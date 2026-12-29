#include "support.hpp"

using namespace qlora;

template<Adapter T>
void verify(Compute<T> alpha) {
    test::Fixture<T> f({5, 63, 9, 3});
    const auto [n, k, r, batch] = f.shape;
    const double gain = alpha / double(r);
    const auto frozen = f.base;
    std::vector<double> da(f.da.size()), db(f.db.size()), dx(f.dx.size());

    // Expand each loss term directly, independently of the kernel's projections.
    for (std::size_t s = 0; s < batch; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
            const double d = f.dy[s * n + i];
            for (std::size_t j = 0; j < k; ++j) {
                dx[s * k + j] += d * f.entry(i, j);
                for (std::size_t q = 0; q < r; ++q) {
                    const double a = test::widen(f.a[q * k + j]);
                    const double b = test::widen(f.b[i * r + q]);
                    da[q * k + j] += gain * d * f.x[s * k + j] * b;
                    db[i * r + q] += gain * d * f.x[s * k + j] * a;
                    dx[s * k + j] += gain * d * a * b;
                }
            }
        }
    }

    Workspace<Compute<T>> workspace(f.scratch);
    Plan<T> plan(f.shape, alpha);
    const auto check = [](const auto& result, const auto& expected) {
        for (std::size_t i = 0; i < result.size(); ++i)
            test::near(result[i], expected[i], std::same_as<T, double> ? 1e-13 : 2e-6);
    };
    for (int pass = 0; pass < 2; ++pass) {
        std::fill(f.scratch.begin(), f.scratch.end(), std::numeric_limits<Compute<T>>::quiet_NaN());
        plan.backward(f.weights(), f.x, f.dy, f.grads(), workspace);
        check(f.da, da);
        check(f.db, db);
        check(f.dx, dx);
    }
    for (std::size_t i = 0; i < frozen.size(); ++i) {
        CHECK(f.base[i].scale == frozen[i].scale);
        CHECK(f.base[i].data == frozen[i].data);
    }
}

int main() {
    for (float alpha : {0.f, -3.5f, 8.f}) {
        verify<float>(alpha);
        verify<double>(alpha);
        verify<BFloat16>(alpha);
    }
}
