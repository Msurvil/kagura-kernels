#include "check.hpp"

int main() {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr auto high_bit = limit / 2 + 1;
    std::size_t offsets[]{7, 7, 7};
    gla::Scratch scratch[3];
    scratch[2].id = 42;
    test::verify({}, {}, gla::plan({}, {}, {}));
    const gla::Interval empty[]{{0, limit, 0, high_bit}, {limit, limit, 0}};
    test::verify(empty, offsets, gla::plan(empty, offsets, scratch, 5));

    const gla::Tensor tensors[]{{limit, 0, high_bit}, {limit, limit}};
    const gla::Use uses[]{{0, limit - 1}};
    gla::Interval ranges[2]{};
    CHECK(gla::analyze(limit, tensors, uses, ranges) == gla::Status::ok);
    const auto full = gla::plan(ranges, offsets, scratch);
    test::verify(ranges, offsets, full);
    CHECK(full.peak_bytes == limit && full.optimal);
    ranges[0].last = limit;
    CHECK(gla::plan(ranges, offsets, scratch).status == gla::Status::overflow);

    // Chronological placement overflows. Reversing the order fits exactly.
    ranges[0] = {0, limit, high_bit - 1, high_bit};
    ranges[1] = {1, limit, high_bit, high_bit};
    const auto reversed = gla::plan(ranges, offsets, scratch, 4);
    test::verify(ranges, offsets, reversed);
    CHECK(reversed.peak_bytes == limit && offsets[1] == 0 && offsets[0] == high_bit);
    CHECK(offsets[2] == 7 && scratch[2].id == 42);
    // Three aligned starts cannot fit, even though the sum is representable.
    ranges[0] = {0, 1, high_bit / 2 + 1, high_bit};
    ranges[1] = {1, 1, high_bit / 2 + 1, high_bit};
    const gla::Interval impossible[]{ranges[0], ranges[1], {1, 1, 1, high_bit}};
    CHECK(gla::plan(impossible, offsets, scratch, 32).status == gla::Status::overflow);
    CHECK(offsets[2] == 7);
    return 0;
}
