#include <mxfp4/codec.hpp>

#include "check.hpp"

#include <cmath>

using namespace mxfp4;

static_assert(dequantize(7, 127) == 6.0f);
static_assert(dequantize(11, 128) == -3.0f);
static_assert(std::bit_cast<std::uint32_t>(dequantize(8, 0)) == 0x80000000u);

void test() {
    // Independent binary32 reference, including underflow into subnormals.
    constexpr float values[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    for (int s = 0; s <= 255; ++s) {
        for (std::uint8_t c = 0; c < 16; ++c) {
            float magnitude = values[c % 8];
            float expected = std::ldexp(c < 8 ? magnitude : -magnitude, s - 127);
            auto bits = s == 255 ? 0x7fc00000u : std::bit_cast<std::uint32_t>(expected);
            const auto value = dequantize(c, static_cast<std::uint8_t>(s));
            CHECK(std::bit_cast<std::uint32_t>(value) == bits);
        }
    }

    const Codec automatic;
    CHECK(automatic.backend() == (avx2_available() ? Backend::avx2 : Backend::scalar));
    if (!avx2_available()) rejects([] { Codec unavailable(Backend::avx2); });

    for (auto backend : {Backend::scalar, Backend::automatic}) {
        Codec codec(backend);
        for (unsigned base = 0; base < 256; ++base) {
            Codes codes;
            Packed expected;
            for (unsigned i = 0; i < 16; ++i) {
                expected[i] = static_cast<std::uint8_t>(base + i * 39);
                codes[2 * i] = expected[i] % 16;
                codes[2 * i + 1] = expected[i] / 16;
            }
            const Block block = codec.pack(codes, static_cast<std::uint8_t>(base));
            CHECK(block.scale == base && block.packed == expected);
            CHECK(codec.unpack(block) == codes);
        }
        for (std::size_t i = 0; i < 32; ++i) {
            Codes invalid{};
            invalid[i] = i % 2 ? 255 : 16;
            rejects([&] { codec.pack(invalid, 127); });
        }
    }
}
