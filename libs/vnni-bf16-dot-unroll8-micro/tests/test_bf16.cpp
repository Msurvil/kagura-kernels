#include "support.hpp"

#include <bit>

int main() {
    using vnni::bf16;
    static_assert(bf16::from_float(1.0f).bits == 0x3f80);
    static_assert(bf16{0xc020}.to_float() == -2.5f);

    for (std::uint32_t i = 0; i <= 0xffffu; ++i) {
        const bf16 a{static_cast<std::uint16_t>(i)};
        const float f = a.to_float();
        test::check(std::bit_cast<std::uint32_t>(f) == (i << 16));
        const bool nan = (i & 0x7fff) > 0x7f80;
        test::check(bf16::from_float(f).bits == (nan ? i | 0x40 : i));
    }
    constexpr auto rounded = [](std::uint32_t word) {
        return bf16::from_float(std::bit_cast<float>(word)).bits;
    };
    test::check(rounded(0x3f808000u) == 0x3f80);
    test::check(rounded(0x3f808001u) == 0x3f81);
    test::check(rounded(0xbf818000u) == 0xbf82);
    test::check(rounded(0x00008000u) == 0);
    test::check(rounded(0x80008001u) == 0x8001);
    test::check(rounded(0x007fffffu) == 0x0080);
    test::check(rounded(0x7f7fffffu) == 0x7f80);
    test::check(rounded(0xff800001u) == 0xffc0);
}
