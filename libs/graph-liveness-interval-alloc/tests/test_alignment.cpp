#include "check.hpp"

int main() {
    std::size_t offsets[4]{};
    gla::Scratch scratch[4];
    const gla::Interval uniform[]{{0, 1, 3, 8}, {0, 2, 3, 8}, {1, 1, 3, 8}, {2, 2, 3, 8}};
    const auto padded = gla::plan(uniform, offsets, scratch);
    test::verify(uniform, offsets, padded);
    CHECK(padded.lower_bound == 9 && padded.peak_bytes == 19 && padded.optimal);

    const gla::Interval mixed[]{{0, 1, 7}, {1, 2, 3, 16}, {1, 2, 1, 4}, {2, 3, 0, 64}};
    const auto result = gla::plan(mixed, offsets, scratch, 100);
    test::verify(mixed, offsets, result);
    CHECK(result.alignment == 16 && result.peak_bytes == 12 && result.optimal);
    return 0;
}
