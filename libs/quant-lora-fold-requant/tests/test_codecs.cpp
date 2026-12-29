#include "support.hpp"

int main() {
    using namespace test;
    for (const auto f : test::formats) {
        Bytes bytes(qlfr::block_bytes(f), 255);
        Floats zero(32);
        CHECK(qlfr::quantize_block(f, zero, bytes) == Status::ok);
        CHECK(bytes == Bytes(bytes.size()));
        CHECK(test::decode({1, 32, f, bytes}) == zero);
    }

    Bytes mx4(17);
    mx4[0] = 127;
    mx4[1] = 0x21;
    mx4[2] = 0xc3;
    mx4[3] = 0x65;
    mx4[4] = 0x7f;
    const Floats grid{0.5f, 1, 1.5f, -2, 3, 4, -6, 6};
    CHECK(test::decode({1, 8, Format::mxfp4, mx4}) == grid);
    CHECK(test::encode(1, 8, Format::mxfp4, grid) == mx4);

    Bytes mx8(33);
    mx8[0] = 128;
    mx8[1] = 1;
    mx8[2] = 0xb8;
    mx8[3] = 0x7e;
    const Floats values{0x1p-8f, -2, 896};
    CHECK(test::decode({1, 3, Format::mxfp8, mx8}) == values);
    CHECK(test::encode(1, 3, Format::mxfp8, values) == mx8);
    mx8[0] = 0;
    CHECK(test::decode({1, 1, Format::mxfp8, mx8})[0] == 0x1p-136f);

    Bytes q(34);
    q[1] = 0xb8;
    q[2] = 128;
    q[3] = 127;
    q[4] = 0xff;
    CHECK(test::decode({1, 3, Format::q8_0, q}) == Floats({64, -63.5f, 0.5f}));
    q[0] = 1;
    q[1] = 0;
    CHECK(test::decode({1, 1, Format::q8_0, q})[0] == -0x1p-17f);

    for (const auto f : test::formats) {
        const auto huge = std::numeric_limits<float>::max();
        const auto bytes = test::encode(1, 3, f, {huge, -huge, 0});
        const auto result = test::decode({1, 3, f, bytes});
        CHECK(std::isfinite(result[0]) && result[0] > 0 && result[1] < 0);
        const auto tiny = std::numeric_limits<float>::denorm_min();
        const auto empty = test::encode(1, 1, f, {tiny});
        CHECK(test::decode({1, 1, f, empty})[0] == 0);
    }
}
