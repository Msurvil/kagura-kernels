#include "check.hpp"

namespace test {

template<std::size_t N>
void verify_table() {
    const auto& table = xmm_lut::codebook<N>();
    CHECK(reinterpret_cast<std::uintptr_t>(table.entries) % 64 == 0);
    bool seen[6561]{};
    for (unsigned i = 0; i < N; ++i) {
        const auto& entry = table.entries[i];
        CHECK(reinterpret_cast<std::uintptr_t>(&entry) % 8 == 0);
        const auto lanes = entry.lanes();
        unsigned value = 0;
        for (const int lane : lanes) {
            CHECK(lane >= -1 && lane <= 1);
            value = value * 3 + static_cast<unsigned>(lane + 1);
        }
        CHECK(!seen[value]);
        seen[value] = true;
        if (i < 256) CHECK(lanes == xmm_lut::lut256.entries[i].lanes());
        for (unsigned p = 0; p < 4; ++p) {
            const bool single = (lanes[2 * p] == 0) != (lanes[2 * p + 1] == 0);
            CHECK(single == ((i & (256u << p)) != 0));
        }
    }
}

} // namespace test

int main() {
    test::verify_table<256>();
    test::verify_table<2048>();
    CHECK(xmm_lut::lut256.entries[0].lanes() == xmm_lut::Lanes{});
    CHECK(xmm_lut::lut256.entries[0xff].lanes() == xmm_lut::Lanes{1,-1,-1,1,1,-1,-1,1});
    CHECK(xmm_lut::lut2048.entries[0x700].lanes() == xmm_lut::Lanes{1,0,0,1,1,0,0,0});
    CHECK(xmm_lut::lut2048.entries[0x7ff].lanes() == xmm_lut::Lanes{0,-1,-1,0,0,-1,-1,1});
}
