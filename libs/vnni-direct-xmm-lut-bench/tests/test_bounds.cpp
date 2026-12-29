#include "check.hpp"

int main() {
    using namespace xmm_lut;
    PackedBlock<2048> w[2]{};
    Q8 x[2]{};
    Result y[3]{{7, 1}, {8, 2}, {9, 3}};
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr Shape invalid[] = {
        {1, 1, 0}, {1, 1, 9}, {1, 0, 1}, {1, max_blocks_per_row + 1, 1},
        {limit / 2 + 1, 2, 1}, {limit / 8 + 1, 1, 8}
    };
    for (auto shape : invalid)
        CHECK(xmm_lut::gemv<2048>(shape, w, x, y) == Status::invalid_shape);

    constexpr Shape s{1, 2, 1};
    std::span<Result> one(y + 1, 1);
    CHECK(xmm_lut::gemv<2048>(s, {w, 1}, x, one) == Status::size_mismatch);
    CHECK(xmm_lut::gemv<2048>(s, w, {x, 1}, one) == Status::size_mismatch);
    CHECK(xmm_lut::gemv<2048>(s, w, x, {}) == Status::size_mismatch);
    CHECK(xmm_lut::gemv<2048>(s, w, x, y) == Status::size_mismatch);
    CHECK(xmm_lut::gemv<2048>({0, 2, 1}, {}, x, {}) == Status::ok);
    CHECK(y[1].sum == 8 && y[1].scaled == 2);
    w[1].bytes.back() = 255;
    x[1].values.back() = 255;
    CHECK(xmm_lut::gemv<2048>(s, w, x, one) == Status::ok);
    CHECK(y[1].sum == 255);
    CHECK(y[0].sum == 7 && y[2].sum == 9);
}
