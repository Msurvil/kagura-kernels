#include "check.hpp"

#include <algorithm>
#include <vector>

int main() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    for (const auto dim : test::dimensions) {
        std::vector<float> values(dim * 5);
        std::vector<float> out(dim);
        std::vector<double> gold(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            values[i] = static_cast<float>(i) / 64;
            values[dim + i] = std::numeric_limits<float>::quiet_NaN();
            values[2 * dim + i] = -3;
            values[3 * dim + i] = -values[i];
            values[4 * dim + i] = 1;
        }
        for (const float offset : {-1000.0f, 0.0f, 1000.0f}) {
            const std::array scores{offset - 2, -inf, offset - 10000, offset, offset - 2};
            const auto full = prefill::attention_reference(scores, values, gold);
            const double w = std::exp(-2.0);
            CHECK(full);
            CHECK(full.stats.max == offset);
            CHECK(test::near(full.stats.sum_exp, 1 + 2 * w));
            for (std::size_t i = 0; i < dim; ++i) {
                const double expected = (w * (values[i] + 1.0) - values[i]) / (1 + 2 * w);
                CHECK(test::near(gold[i], expected));
            }
            for (const auto backend : test::available_backends()) {
                const auto result = prefill::attention_chunk(scores, values, out, backend);
                CHECK(result);
                CHECK(result.stats.max == offset);
                CHECK(test::near(result.stats.sum_exp, full.stats.sum_exp));
                for (std::size_t i = 0; i < dim; ++i) {
                    CHECK(test::near(out[i], gold[i], 1e-6));
                }
            }
        }
        const std::array empty{-inf, -inf, -inf, -inf, -inf};
        for (const auto scores : {std::span<const float>{empty}, std::span<const float>{}}) {
            const auto rows = std::span{values}.first(scores.size() * dim);
            std::fill(out.begin(), out.end(), 7);
            std::fill(gold.begin(), gold.end(), 7);
            const auto reference = prefill::attention_reference(scores, rows, gold);
            const auto chunk = prefill::attention_chunk(scores, rows, out);
            CHECK(reference && chunk);
            CHECK(chunk.stats.lse() == prefill::masked && reference.stats.lse() == prefill::masked);
            for (std::size_t i = 0; i < dim; ++i) {
                CHECK(out[i] == 0 && gold[i] == 0);
            }
        }
    }
}
