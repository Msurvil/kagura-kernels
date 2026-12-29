#include "reference.hpp"

#include <array>

using namespace test;

int main() {
    using Shape = std::array<size_t, 2>;
    const auto selected = muon::avx2_available() ? muon::Backend::avx2 : muon::Backend::scalar;
    for (auto [m, n] : {Shape{1, 1}, Shape{1, 35}, Shape{23, 1}, Shape{16, 16},
                        Shape{37, 13}, Shape{12, 45}, Shape{39, 39},
                        Shape{17, 201}, Shape{99, 103}}) {
        muon::Workspace scalar(m, n, muon::Backend::scalar);
        muon::Workspace dispatched(m, n);
        muon::Workspace explicit_backend(m, n, selected);
        check(dispatched.backend() == selected, "wrong automatic dispatch");
        const auto x = random_buffer(m * n, 1234);
        constexpr float eps = 1.0e-7f;
        auto y = x;
        Buffer baseline(m * n), repeat(m * n);
        scalar.orthogonalize(x, baseline, eps);
        dispatched.orthogonalize(y, y, eps);
        explicit_backend.orthogonalize(x, repeat, eps);
        check(y == repeat, "in-place or dispatch mismatch");
        dispatched.orthogonalize(x, repeat, eps);
        check(y == repeat, "workspace reuse changed result");

        close(y, baseline, 1.5e-5);
        close(y, reference_project<float>(m, n, x, eps), 2.0e-5);
        close(y, reference_project<double>(m, n, x, eps), 1.5e-5);
    }

    // At the scale of epsilon the additive term measurably changes the map.
    muon::Workspace work(2, 3);
    const Buffer tiny{1.0e-8f, -3.0e-8f, 0.0f, 4.0e-8f, 1.0e-8f, -2.0e-8f};
    Buffer result(tiny.size());
    for (float epsilon : {1.0e-9f, 1.0e-7f, 1.0e-4f}) {
        work.orthogonalize(tiny, result, epsilon);
        close(result, reference_project<double>(2, 3, tiny, epsilon), 1.5e-5);
    }
}
