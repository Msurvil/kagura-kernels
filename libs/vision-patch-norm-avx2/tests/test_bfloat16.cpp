#include "support.hpp"

static_assert(vpn::to_bfloat16(std::bit_cast<float>(0x3f808000U)) == 0x3f80U);
static_assert(vpn::to_bfloat16(std::bit_cast<float>(0x3f818000U)) == 0x3f82U);
static_assert(std::bit_cast<std::uint32_t>(vpn::to_float(0x8000)) == 0x80000000U);

int main() {
    // Cover every retained half, both sides of halfway, carries, infinities,
    // subnormals, signed zeros and quieting a truncated NaN payload.
    for (std::uint32_t hi = 0; hi < 65536; ++hi) {
        for (const auto lo : {0U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU}) {
            const auto bits = hi * 65536U + lo;
            const bool nan = (bits & 0x7fffffffU) > 0x7f800000U;
            const bool up = lo > 32768 || (lo == 32768 && hi % 2 == 1);
            const auto expected = static_cast<vpn::BFloat16>(nan ? hi | 0x40U : hi + up);
            test::require(vpn::to_bfloat16(std::bit_cast<float>(bits)) == expected, "RNE mismatch");
        }
        const auto value = vpn::to_float(static_cast<vpn::BFloat16>(hi));
        test::require(std::bit_cast<std::uint32_t>(value) == hi << 16, "BF16 widening");
    }

    // Black pixels and negative means place exact ties in vector stores
    // and in the one-pixel remainder of each patch row.
    test::Picture source(10, 5);
    std::fill(source.bytes.begin(), source.bytes.end(), 0);
    const std::array<vpn::BFloat16, 3> expected{0x3f80, 0xbf82, 0x0080};
    const vpn::Options opt{10, 5, 5, vpn::Filter::bilinear,
        {-std::bit_cast<float>(0x3f808000U), -std::bit_cast<float>(0xbf818000U),
         -std::bit_cast<float>(0x007f8000U)}};
    for (auto backend : {vpn::Backend::scalar, test::fast()}) {
        const auto result = test::run<vpn::BFloat16>(source.view(), std::array{source.full()}, opt, backend);
        for (std::size_t i = 0; i < result.size(); ++i) {
            test::require(result[i] == expected[i / 25 % 3], "tie in packed output");
        }
    }
    return 0;
}
