#include "test_support.hpp"

#include <cmath>
#include <immintrin.h>

namespace {
void check_peak(float x, int index, int scale) {
    test::Values input{};
    input[index] = x;
    const auto block = mxfp8::avx2::encode_block(input);
    CHECK(block.scale == scale);
    CHECK(block == mxfp8::scalar::encode_block(input));
}

void check_environment() {
    // Include FP32 subnormals, halfway cases, and the smallest normal.
    test::Values input{};
    for (unsigned i = 0; i < 32; ++i) {
        input[i] = std::bit_cast<float>((i << 19) | ((i & 1) << 31));
    }
    input[0] = std::bit_cast<float>(0x00001001u);
    input[1] = -0x1p-137f;
    input[2] = 0x1.1p-128f;
    const unsigned saved = _mm_getcsr();
    for (int s = 0; s <= 11; ++s) {
        const auto scale = static_cast<std::uint8_t>(s);
        const auto block = mxfp8::scalar::encode_block(input, scale);
        test::Values reference;
        mxfp8::scalar::decode_block(block, reference);
        for (unsigned direction : {0u, 0x2000u, 0x4000u, 0x6000u}) {
            _mm_setcsr((saved & ~0x6000u) | direction | 0x8040u);
            const auto scalar = mxfp8::scalar::encode_block(input, scale);
            const auto vector = mxfp8::avx2::encode_block(input, scale);
            test::Values a, b;
            mxfp8::scalar::decode_block(block, a);
            mxfp8::avx2::decode_block(block, b);
            _mm_setcsr(saved);
            CHECK(scalar == block);
            CHECK(vector == block);
            test::compare(reference, a);
            test::compare(reference, b);
        }
    }
}
} // namespace

int main() {
    constexpr float limit = std::numeric_limits<float>::max();
    ::check_peak(-0.0f, 31, 127);
    ::check_peak(std::numeric_limits<float>::denorm_min(), 3, 0);
    ::check_peak(-limit, 19, 247);
    for (int s = 0; s <= 246; ++s) {
        const float edge = std::ldexp(448.0f, s - 127);
        for (int i = 0; i < 32; ++i) {
            ::check_peak(std::nextafter(edge, 0.0f), i, s);
            ::check_peak(-edge, i, s);
            ::check_peak(std::nextafter(edge, limit), i, s + 1);
        }
    }
    constexpr float inf = std::numeric_limits<float>::infinity();
    const float nan = std::bit_cast<float>(0x7fc01234u);
    test::Values values{inf, -inf, nan, -nan, -0.0f};
    const mxfp8::Block expected{{126, 254, 127, 255, 128}, 127};
    CHECK(mxfp8::avx2::encode_block(values) == expected);
    CHECK(mxfp8::scalar::encode_block(values) == expected);
    values.back() = 1.0f;
    const auto mixed = mxfp8::avx2::encode_block(values);
    CHECK(mixed.scale == 119);
    CHECK(mixed == mxfp8::scalar::encode_block(values));
    CHECK(mixed.codes.back() == 120);
    ::check_environment();
}
