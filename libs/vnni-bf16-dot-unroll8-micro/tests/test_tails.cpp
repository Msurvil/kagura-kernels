#include "support.hpp"

#include <memory>

namespace test {

template<class T>
void tails() {
    constexpr std::size_t rows = 7;
    constexpr std::size_t m = 3;
    for (std::size_t k = 1; k <= 193; ++k) {
        // Offset every start and put the last element immediately before
        // the allocation boundary so ASan also checks partial vector loads.
        auto weights = std::make_unique<vnni::bf16[]>(rows * k + 1);
        auto activations = std::make_unique<T[]>(m * k + 1);
        std::span<vnni::bf16> w(weights.get() + 1, rows * k);
        std::span<T> x(activations.get() + 1, m * k);
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i] = vnni::bf16::from_float(static_cast<float>(i % 29) - 12);
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = test::encode<T>(static_cast<float>(i % 13) - 4);
        }
        std::array<double, rows * m> ref{};
        std::array<float, rows * m + 2> storage{};
        test::check(vnni::gemv_reference({rows, k, m}, w, x, ref));
        for (auto mode : test::kernels) {
            storage.fill(-12345.0f);
            auto y = std::span(storage).subspan(1, rows * m);
            test::check(vnni::gemv({rows, k, m}, w, x, y, mode));
            for (std::size_t i = 0; i < y.size(); ++i) {
                test::check(y[i] == ref[i]);
            }
            test::check(storage.front() == -12345.0f && storage.back() == -12345.0f);
            test::check(vnni::dot(w.data() + (rows - 1) * k, x.data() + (m - 1) * k,
                                  k, mode) == ref.back());
        }
    }
}

} // namespace test

int main() {
    test::tails<float>();
    test::tails<vnni::bf16>();
}
