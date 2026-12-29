#include "support.hpp"

int main() {
    test::samples decoded{}, expected{};
    iq::block15 a;
    a.bytes[3] = 0x3f; // d = 0.5
    a.bytes[4] = 0;
    a.bytes[5] = 1;
    a.bytes[35] = 255;
    a.bytes[36] = 2;
    a.bytes[39] = 0x80;
    a.bytes[40] = 0x53;
    a.bytes[47] = 0xf0;
    CHECK(iq::decode(a, decoded));
    expected[0] = 1.5f;
    expected[9] = -1.5f;
    expected[16] = expected[24] = 2.5f;
    expected[240] = 7.5f;
    expected[249] = -7.5f;
    expected[251] = expected[252] = expected[253] = expected[254] = 7.5f;
    CHECK(decoded == expected);

    iq::block20 b;
    b.bytes[3] = 0x3f;
    b.bytes[4] = 1;
    b.bytes[5] = 0x81;
    b.bytes[35] = 255;
    b.bytes[36] = 0x81;
    b.bytes[51] = 0xa0;
    b.bytes[52] = 0x81; // q = 1, 2, 3, 4
    b.bytes[53] = 0x30;
    b.bytes[54] = 0x10;
    b.bytes[63] = 0xfc; // q[15] = 63
    expected.fill(0);
    for (unsigned i = 0; i < 64; ++i) {
        expected[i] = 0.5f * float(1 + i / 16);
    }
    expected[0] = -1.5f;
    expected[4] = -0.5f;
    expected[8] = 1.5f;
    expected[11] = -0.5f;
    for (unsigned i = 240; i < 256; ++i) {
        expected[i] = 31.5f;
    }
    expected[249] = expected[251] = -31.5f;
    expected[252] = expected[254] = -94.5f;
    expected[253] = expected[255] = 94.5f;
    CHECK(iq::decode(b, decoded));
    CHECK(decoded == expected);

    // Constant-magnitude inputs with alternating signs give exact wire images.
    iq::block15 expected_a;
    iq::block20 expected_b;
    expected_a.bytes[3] = expected_b.bytes[3] = 0x3f;
    for (unsigned i = 36; i < 48; ++i) {
        expected_a.bytes[i] = i < 40 ? 0xaa : 0xff;
    }
    for (unsigned i = 36; i < 64; ++i) {
        expected_b.bytes[i] = i < 52 ? 0xf0 : 0xff;
    }
    test::samples sparse{}, dense{};
    for (unsigned v = 0; v < 32; ++v) {
        const float sign = v % 2 ? -1.0f : 1.0f;
        sparse[8 * v + v % 8] = sign * 7.5f;
        expected_a.bytes[4 + v] = static_cast<std::uint8_t>(v % 8);
        for (unsigned k = 0; k < 8; ++k) {
            dense[8 * v + k] = sign * 31.5f;
        }
    }
    CHECK(iq::encode(sparse, a));
    CHECK(a.bytes == expected_a.bytes);
    CHECK(iq::encode(dense, b));
    CHECK(b.bytes == expected_b.bytes);
}
