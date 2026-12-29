#include "check.hpp"
#include "vector_math.hpp"

#include <array>
#include <bit>

int main() {
    namespace sq = swiglu_q8;
    // Every finite high half, both signs, and both sides of every tie.
    for (std::uint32_t hi = 0; hi <= 0xffff; ++hi) {
        if ((hi & 0x7f80u) == 0x7f80u) {
            continue;
        }
        constexpr std::uint32_t tails[] = {0, 1, 0x7ffe, 0x7fff, 0x8000, 0x8001, 0x8002, 0xffff};
        float in[8], out[8];
        for (int j = 0; j < 8; ++j) {
            in[j] = std::bit_cast<float>((hi << 16) | tails[j]);
        }
        _mm256_storeu_ps(out, sq::detail::round_bf16(_mm256_loadu_ps(in)));
        for (int j = 0; j < 8; ++j) {
            const auto expected = hi + (tails[j] > 0x8000u || (tails[j] == 0x8000u && (hi & 1u)));
            test::require(std::bit_cast<std::uint32_t>(out[j]) == (expected << 16));
        }
    }

    // SiLU(64) is exactly 64 in FP64. Make the quantization step one.
    std::array<float, 32> gate{}, up{}, scratch{};
    gate.fill(64.0f);
    up[0] = 127.0f / 64;
    up[1] = 0.5f / 64;
    up[2] = 1.5f / 64;
    up[3] = -2.5f / 64;
    up[4] = -3.5f / 64;
    up[5] = 1.00390625f / 64;
    up[6] = -1.01171875f / 64;
    up[7] = 62.51f / 64;
    std::array<sq::Block, 1> blocks{}, fused{};
    for (auto mode : test::modes) {
        const bool bf16 = mode == sq::Precision::bf16;
        test::require(sq::unfused({1, 32, gate, up}, blocks, scratch, mode));
        test::require(sq::fused({1, 32, gate, up}, fused, mode));
        test::require(test::identical(blocks[0], fused[0]));
        test::require(scratch[5] == (bf16 ? 1.0f : 1.00390625f));
        test::require(scratch[6] == (bf16 ? -1.015625f : -1.01171875f));
        const int codes[] = {127, 0, 2, -2, -4, 1, -1, bf16 ? 62 : 63};
        for (int i = 0; i < 8; ++i) {
            test::require(blocks[0].qs[i] == codes[i]);
        }
    }
}
