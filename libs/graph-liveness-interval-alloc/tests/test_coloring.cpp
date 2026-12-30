#include "check.hpp"

int main() {
    // Unsorted input. At step 2, all three colors are required.
    const gla::Interval ranges[]{{3, 4, 8}, {0, 2, 8}, {2, 3, 8}, {1, 2, 8}, {5, 6, 8}};
    std::array<std::size_t, 5> offsets{};
    std::array<gla::Scratch, 5> scratch{};
    const auto result = gla::plan(ranges, offsets, scratch);
    test::verify(ranges, offsets, result);
    CHECK(result.peak_bytes == 24 && result.optimal);
    CHECK(offsets == std::array<std::size_t, 5>{0, 0, 16, 8, 0});

    // A split free region can hold two simultaneous tensors.
    const gla::Interval split[]{{0, 1, 12}, {0, 2, 4}, {2, 2, 7}, {2, 2, 5}};
    const auto packed = gla::plan(split, offsets, scratch);
    test::verify(split, offsets, packed);
    CHECK(packed.peak_bytes == 16 && offsets[2] == 0 && offsets[3] == 7);
    return 0;
}
