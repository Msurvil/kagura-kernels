#include "support.hpp"

int main() {
    constexpr std::size_t rows = 9, cols = 65;
    const auto w = test::random_values(rows * cols, 175, 0.25f);
    const auto b1 = test::random_values(rows * 3, 92);
    const auto a1 = test::random_values(3 * cols, 350);
    const auto b2 = test::random_values(rows * 7, 723);
    const auto a2 = test::random_values(7 * cols, 137);
    const std::array adapters{qlfr::Adapter{3, 6, b1, a1}, qlfr::Adapter{7, -1.25f, b2, a2},
                              qlfr::Adapter{3, 0, b1, a1}};
    test::Floats scratch(qlfr::scratch_elements(rows, cols, 2));
    for (auto f : test::formats) {
        auto bytes = test::encode(rows, cols, f, w);
        const qlfr::Matrix matrix{rows, cols, f, bytes};
        const auto expected = test::encode(rows, cols, f, test::reference(matrix, adapters));
        CHECK(qlfr::fold(matrix, adapters, {f, bytes}, scratch, {2}));
        CHECK(bytes == expected);
    }

    // Cancellation must happen before quantization, even for coarse MXFP4.
    constexpr auto f = qlfr::Format::mxfp4;
    auto bytes = test::encode(1, 2, f, {0.5f, -0.5f});
    const auto original = bytes;
    const test::Floats left{1}, right{31, -31};
    const std::array inverse{qlfr::Adapter{1, 1, left, right}, qlfr::Adapter{1, -1, left, right}};
    CHECK(qlfr::fold({1, 2, f, bytes}, inverse, {f, bytes}, scratch));
    CHECK(bytes == original);
}
