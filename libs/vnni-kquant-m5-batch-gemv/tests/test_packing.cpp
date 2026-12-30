#include "test.hpp"
#include <cstring>
#include <limits>

int main() {
    test::formats([]<class W> {
        W w{};
        std::array<std::uint8_t, 256> codes{};
        for (unsigned pos = 0; pos < 256; ++pos) {
            const auto value = std::uint8_t(sample::levels<W> - 1);
            codes[pos] = value;
            CHECK(kquant::pack_codes(w, codes));
            codes[pos] = 0;
            const unsigned g = pos / 32, stripe = (pos % 32) / 4, byte = 4 * g + pos % 4;
            for (unsigned i = 0; i < 128; ++i)
                CHECK(w.low[i] == (i == 32 * (stripe / 2) + byte ? 15 << (4 * (stripe % 2)) : 0));
            if constexpr (std::same_as<W, kquant::SB5>) {
                for (unsigned i = 0; i < 32; ++i)
                    CHECK(w.high[i] == (i == byte ? 1 << stripe : 0));
            } else if constexpr (std::same_as<W, kquant::SB6>) {
                for (unsigned i = 0; i < 64; ++i)
                    CHECK(w.high[i] == (i == 32 * (stripe / 4) + byte ? 3 << (2 * (stripe % 4)) : 0));
            }
        }
        codes.back() = sample::levels<W>;
        const auto before = w;
        CHECK(!kquant::pack_codes(w, codes));
        CHECK(std::memcmp(&before, &w, sizeof(W)) == 0);
    });
    std::array<float, 32> x{};
    const auto z = kquant::quantize(x);
    CHECK(z.sum_q == 0 && z.scale == 0);
    x[0] = -127;
    x[1] = 2.5f;
    x[2] = -1.5f;
    const auto q = kquant::quantize(x);
    CHECK(q.scale == 1 && q.qs[0] == -127 && q.qs[1] == 3 && q.qs[2] == -2 && q.sum_q == -126);
    x.fill(std::numeric_limits<float>::denorm_min());
    CHECK(kquant::quantize(x).sum_q == 32);
}
