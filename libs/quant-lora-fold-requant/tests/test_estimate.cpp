#include "support.hpp"

int main() {
    constexpr std::size_t rows = 11, cols = 43;
    const auto w = test::random_values(rows * cols, 415);
    auto b = test::random_values(rows * 4, 963);
    auto a = test::random_values(4 * cols, 273);
    const auto saved_a = a, saved_b = b;
    const std::array adapters{qlfr::Adapter{4, 3.5f, b, a}, qlfr::Adapter{4, -1, b, a}};
    test::Floats scratch(qlfr::scratch_elements(rows, cols, 3));
    for (const auto src : test::formats) {
        auto bytes = test::encode(rows, cols, src, w);
        const auto saved = bytes;
        const qlfr::Matrix matrix{rows, cols, src, bytes};
        for (const auto dst : test::formats) {
            const auto dry = qlfr::estimate(matrix, adapters, dst, scratch, {3});
            CHECK(dry && bytes == saved && saved_a == a && saved_b == b);
            std::fill(scratch.begin(), scratch.end(), -9.f);
            const auto again = qlfr::estimate(matrix, adapters, dst, scratch, {3});
            CHECK(again && test::same_metrics(dry.metrics, again.metrics));
            CHECK(bytes == saved);
            test::Bytes out(qlfr::encoded_size(dst, rows, cols));
            const auto real = qlfr::fold(matrix, adapters, {dst, out}, scratch, {3});
            CHECK(real && test::same_metrics(dry.metrics, real.metrics));
            CHECK(real.metrics.peak_scratch_bytes == dry.metrics.peak_scratch_bytes);
            CHECK(bytes == saved && saved_a == a && saved_b == b);
        }
    }
}
