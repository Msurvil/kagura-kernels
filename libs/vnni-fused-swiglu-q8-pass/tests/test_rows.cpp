#include "check.hpp"

#include <vector>

int main() {
    namespace sq = swiglu_q8;
    for (std::size_t width : {2304, 4096, 8192}) {
        std::vector<float> gate(8 * width, 64), up(8 * width);
        for (std::size_t i = 0; i < up.size(); ++i) {
            const auto row = i / width;
            up[i] = (row % 2 ? -1.0f : 1.0f) * static_cast<float>(1u << row);
        }
        std::vector<sq::Block> out(up.size() / 32);
        for (auto mode : test::modes) {
            for (std::size_t rows = 1; rows <= 8; ++rows) {
                std::fill(out.begin(), out.end(), sq::Block{});
                test::require(sq::fused({rows, width, gate, up}, out, mode));
                for (std::size_t i = 0; i < out.size(); ++i) {
                    const auto row = i * 32 / width;
                    const float expected = row < rows ? 64.0f * static_cast<float>(1u << row) / 127 : 0;
                    const int sum = row < rows ? (row % 2 ? -2032 : 2032) : 0;
                    test::require(out[i].d == expected);
                    test::require(out[i].bsums[0] == sum && out[i].bsums[1] == sum);
                }
            }
        }
    }
}
