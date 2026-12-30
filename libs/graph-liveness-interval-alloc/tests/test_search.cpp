#include "check.hpp"

int main() {
    const gla::Interval packed[]{{2, 2, 5}, {0, 0, 2}, {0, 1, 4}, {0, 2, 3}};
    std::size_t offsets[4]{};
    gla::Scratch scratch[4];
    const auto initial = gla::plan(packed, offsets, scratch);
    test::verify(packed, offsets, initial);
    CHECK(initial.peak_bytes == 10 && !initial.optimal);
    const auto limited = gla::plan(packed, offsets, scratch, 1);
    test::verify(packed, offsets, limited);
    CHECK(limited.peak_bytes == 10 && !limited.optimal);
    const auto improved = gla::plan(packed, offsets, scratch, 64);
    test::verify(packed, offsets, improved);
    CHECK(improved.peak_bytes == 9 && improved.optimal);

    const gla::Interval padded[]{{1, 4, 3, 4}, {3, 3, 6, 4}, {0, 1, 1, 4}, {2, 2, 4}};
    const auto exact = gla::plan(padded, offsets, scratch, 64);
    test::verify(padded, offsets, exact);
    CHECK(exact.peak_bytes == 10 && exact.lower_bound == 9 && exact.optimal);
    return 0;
}
