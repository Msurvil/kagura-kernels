#include "test_support.hpp"

#include <random>

int main() {
    std::mt19937 rng(0xe4e80032u);
    for (std::uint32_t n = 0; n < 65536; ++n) {
        const auto scale = static_cast<std::uint8_t>(n);
        test::Values input;
        for (float& x : input) {
            std::uint32_t bits = static_cast<std::uint32_t>(rng());
            switch ((n >> 8) & 3) {
            case 0: // Unrestricted bits, including infinities and NaN payloads.
                break;
            case 1: // Exercise the lowest two binary32 binades.
                bits &= 0x80ffffffu;
                break;
            case 2: // A narrow band around the requested scale.
                bits = (bits & 0x807fffffu)
                     | (((scale + static_cast<std::uint32_t>(rng() % 21) - 10) & 255u) << 23);
                break;
            case 3: // One shared exponent with random signs and fractions.
                bits = (bits & 0x807fffffu) | (static_cast<std::uint32_t>(scale) << 23);
                break;
            }
            x = std::bit_cast<float>(bits);
        }
        const auto fixed = mxfp8::avx2::encode_block(input, scale);
        CHECK(fixed == mxfp8::scalar::encode_block(input, scale));
        const auto adaptive = mxfp8::avx2::encode_block(input);
        CHECK(adaptive == mxfp8::scalar::encode_block(input));
        test::Values ref, actual;
        mxfp8::scalar::decode_block(adaptive, ref);
        mxfp8::avx2::decode_block(adaptive, actual);
        test::compare(ref, actual);
    }
}
