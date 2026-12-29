#include "check.hpp"

#include <vector>

int main() {
    for (const auto dim : test::dimensions) {
        std::vector<float> a(dim), b(dim), out(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            a[i] = static_cast<float>(i) / 64 - 4;
            b[i] = 1 - static_cast<float>(i) / 128;
        }
        const prefill::Split left{a, {-3, 3}};
        const prefill::Split right{b, {-3 + std::log(2.0), 5}};
        const auto left_lse = prefill::Split::from_lse(a, left.stats.lse());
        const auto right_lse = prefill::Split::from_lse(b, right.stats.lse());

        for (const auto backend : test::available_backends()) {
            for (const auto order : test::orders) {
                for (const auto& splits : {std::array{left, right}, std::array{right, left},
                                           std::array{left_lse, right_lse},
                                           std::array{left, right_lse}}) {
                    const auto result = prefill::merge(splits, out, order, backend);
                    CHECK(result);
                    CHECK(test::near(result.stats.lse(), -3 + std::log(13.0)));
                    for (std::size_t i = 0; i < dim; ++i) {
                        const double expected = (3.0 * a[i] + 10.0 * b[i]) / 13.0;
                        CHECK(test::near(out[i], expected, 3e-7));
                    }
                }
                const std::array odd{left, right, right, left, left};
                const auto result = prefill::merge(odd, out, order, backend);
                CHECK(result);
                CHECK(result.stats.max == right.stats.max);
                CHECK(test::near(result.stats.sum_exp, 14.5));
                for (std::size_t i = 0; i < dim; ++i) {
                    CHECK(test::near(out[i], (9.0 * a[i] + 20.0 * b[i]) / 29.0, 3e-7));
                }
            }
        }
    }
}
