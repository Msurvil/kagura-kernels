#include "support.hpp"

#include <array>

using namespace test;

namespace {

Buffer transpose(const Buffer& x, size_t m, size_t n) {
    Buffer result(x.size());
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            result[j * m + i] = x[i * n + j];
        }
    }
    return result;
}

} // namespace

int main() {
    using Shape = std::array<size_t, 2>;
    for (auto [m, n] : {Shape{31, 13}, Shape{19, 19}, Shape{13, 31}}) {
        muon::Workspace work(m, n), flipped(n, m);
        const auto x = random_buffer(m * n, 981);
        Buffer expected(x.size());
        work.orthogonalize(x, expected);
        auto transposed = transpose(x, m, n);
        flipped.orthogonalize(transposed, transposed);
        close(transpose(transposed, n, m), expected, 1.5e-5);
        for (float factor : {0.05f, 3.75f, 1.0e20f}) {
            Buffer scaled = x;
            for (auto& value : scaled) {
                value *= factor;
            }
            work.orthogonalize(scaled, scaled);
            close(scaled, expected, 1.5e-5);

            Buffer v(x.size()), scaled_v(x.size()), w(x.size()), scaled_w(x.size());
            for (unsigned step = 0; step < 4; ++step) {
                const auto gradient = random_buffer(x.size(), 29 + step);
                auto scaled_gradient = gradient;
                for (auto& value : scaled_gradient) {
                    value *= factor;
                }
                work.step(w, gradient, v);
                work.step(scaled_w, scaled_gradient, scaled_v);
                close(w, scaled_w, 2.0e-5);
            }
        }
    }
}
