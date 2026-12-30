#include "check.hpp"

int main() {
    // Residual chain, with one early result retained for a second output.
    constexpr std::size_t steps = 12, width = 8, size = width * sizeof(float);
    std::array<gla::Tensor, steps + 1> tensors{};
    std::array<gla::Use, steps * 2> uses{};
    tensors[0] = {size, 0, 16};
    for (std::size_t i = 1; i <= steps; ++i) {
        tensors[i] = {size, i, 16, i == 2 || i == steps};
        uses[2 * i - 2] = {i - 1, i};
        uses[2 * i - 1] = {(i - 1) / 3 * 3, i};
    }
    std::array<gla::Interval, steps + 1> ranges{};
    std::array<gla::Scratch, steps + 1> scratch{};
    std::array<std::size_t, steps + 1> offsets{};
    CHECK(gla::analyze(steps, tensors, uses, ranges) == gla::Status::ok);
    const auto result = gla::plan(ranges, offsets, scratch);
    test::verify(ranges, offsets, result);
    CHECK(result.peak_bytes == 4 * size);
    alignas(16) std::array<float, 4 * width> arena{};
    std::array<std::array<float, width>, steps + 1> reference{};
    auto lane = [&](std::size_t id, std::size_t j) -> float& {
        return arena[offsets[id] / sizeof(float) + j];
    };
    for (std::size_t j = 0; j < width; ++j) lane(0, j) = reference[0][j] = static_cast<float>(j + 1);
    for (std::size_t i = 1; i <= steps; ++i) {
        const auto skip = uses[2 * i - 1].tensor;
        for (std::size_t j = 0; j < width; ++j) {
            reference[i][j] = 0.25f * reference[i - 1][j] + 0.5f * reference[skip][j];
            lane(i, j) = 0.25f * lane(i - 1, j) + 0.5f * lane(skip, j);
        }
    }
    for (std::size_t j = 0; j < width; ++j) {
        CHECK(lane(2, j) == reference[2][j]);
        CHECK(lane(steps, j) == reference[steps][j]);
    }
    return 0;
}
