#include "support.hpp"

int main() {
    constexpr std::size_t rows = 37, cols = 71, rank = 16;
    const auto w = test::random_values(rows * cols, 733);
    const auto b = test::random_values(rows * rank, 821, 0.45f);
    const auto a = test::random_values(rank * cols, 46, 0.3f);
    const std::array adapters{qlfr::Adapter{rank, 12.5f, b, a}};
    test::Floats scratch(qlfr::scratch_elements(rows, cols, 6));
    for (const auto src : test::formats) {
        const auto base = test::encode(rows, cols, src, w);
        const qlfr::Matrix m{rows, cols, src, base};
        const auto reference = test::reference(m, adapters);
        for (const auto dst : test::formats) {
            test::Bytes folded(qlfr::encoded_size(dst, rows, cols));
            const auto result = qlfr::fold(m, adapters, {dst, folded}, scratch, {6});
            CHECK(result);
            CHECK(folded == test::encode(rows, cols, dst, reference));
            std::printf("%d -> %d cosine %.10f, max abs %.9f\n",
                        static_cast<int>(src), static_cast<int>(dst),
                        result.metrics.cosine, result.metrics.max_abs_error);
            if (dst == qlfr::Format::mxfp4) {
                CHECK(result.metrics.cosine >= 0.98);
                CHECK(result.metrics.max_abs_error <= 0.5);
            } else {
                CHECK(result.metrics.cosine >= 0.999);
            }
        }
    }
}
