#include "check.hpp"

#include <array>

int main() {
    namespace sq = swiglu_q8;
    std::array<float, 32> gate{}, up{};
    gate.fill(64.0f);
    std::array<sq::Block, 1> out{};
    for (auto mode : test::modes) {
        for (int peak = 0; peak < 34; ++peak) {
            int expected[32], sums[2] = {};
            for (int i = 0; i < 32; ++i) {
                int q = (i * 37) % 239 - 119;
                if (i == peak || peak >= 32) {
                    q = (peak % 2 == 0) ? 127 : -127;
                }
                expected[i] = q;
                sums[i / 16] += q;
                up[i] = static_cast<float>(q) / 32;
            }
            test::require(sq::fused({1, 32, gate, up}, out, mode));
            test::require(out[0].d == 2.0f);
            for (int i = 0; i < 32; ++i) {
                test::require(out[0].qs[i] == expected[i]);
                test::require(out[0].uq[i] == expected[i] + 128);
            }
            test::require(out[0].bsums[0] == sums[0] && out[0].bsums[1] == sums[1]);
        }
    }
}
