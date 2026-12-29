#include "support.hpp"

namespace test {

void verify_book(iq::format kind) {
    const bool ternary = kind == iq::format::ternary;
    const unsigned patterns = ternary ? 2 : 16;
    std::array<bool, 65536> seen{};
    for (unsigned i = 0; i < 256; ++i) {
        const auto base = iq::codeword(kind, static_cast<std::uint8_t>(i), 0);
        for (unsigned s = 0; s < patterns; ++s) {
            const auto lanes = iq::codeword(kind, static_cast<std::uint8_t>(i),
                                            static_cast<std::uint8_t>(s));
            unsigned key = 0;
            for (unsigned k = 0; k < 8; ++k) {
                const int c = lanes[k];
                const bool flipped = ternary ? s != 0 : (s & (1u << (k % 4))) != 0;
                CHECK(c == (flipped ? -base[k] : base[k]));
                if (ternary) {
                    CHECK(c >= -1 && c <= 1);
                    key = 3 * key + static_cast<unsigned>(c + 1);
                } else {
                    CHECK(std::abs(c) == 1 || std::abs(c) == 3);
                    key = 4 * key + static_cast<unsigned>((c + 3) / 2);
                }
            }
            CHECK(!seen[key]);
            seen[key] = true;
        }
    }
}

} // namespace test

int main() {
    static_assert(sizeof(iq::block15) * 8 == 384);
    static_assert(sizeof(iq::block20) * 8 == 512);
    test::verify_book(iq::format::ternary);
    test::verify_book(iq::format::quaternary);
}
