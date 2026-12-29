#include "check.hpp"

#include <vector>

namespace test {

template<std::size_t N>
void extremes(std::size_t blocks, std::size_t tokens) {
    using namespace xmm_lut;
    const Shape shape{3, blocks, tokens};
    std::vector<Q8> x(blocks * tokens);
    for (auto& block : x) block.values.fill(255);
    std::vector<PackedBlock<N>> w(3 * blocks);
    std::vector<Result> out(3 * tokens);
    constexpr int sign[] = {1, -1, 0};
    for (unsigned row = 0; row < 3; ++row) {
        Keys keys{};
        keys.fill(static_cast<std::uint16_t>(row == 0 ? 0x55 : row == 1 ? 0xaa : 0));
        for (std::size_t i = 0; i < blocks; ++i)
            CHECK(xmm_lut::pack(keys, w[row * blocks + i]));
    }

    constexpr float scale = -0.00231f;
    for (const auto path : {Backend::scalar, Backend::gpr, Backend::direct_xmm}) {
        CHECK(xmm_lut::gemv<N>(shape, w, x, out, {path, Dot::automatic, scale}) == Status::ok);
        for (std::size_t i = 0; i < out.size(); ++i) {
            const auto expected = sign[i / tokens] * 255 * 256 * static_cast<int>(blocks);
            CHECK(out[i].sum == expected);
            CHECK(std::bit_cast<std::uint32_t>(out[i].scaled)
                  == std::bit_cast<std::uint32_t>(static_cast<float>(expected) * scale));
        }
    }

    // Break the multiple of 256 so a long row also exercises FP32 rounding.
    x[0].values[0] = 254;
    for (const auto path : {Backend::scalar, Backend::gpr, Backend::direct_xmm}) {
        CHECK(xmm_lut::gemv<N>(shape, w, x, out, {path, Dot::automatic, scale}) == Status::ok);
        const auto expected = 255 * 256 * static_cast<int>(blocks) - 1;
        CHECK(out[0].sum == expected);
        CHECK(out[0].scaled == static_cast<float>(expected) * scale);
    }
}

} // namespace test

int main() {
    test::extremes<256>(xmm_lut::max_blocks_per_row, 1);
    test::extremes<2048>(xmm_lut::max_blocks_per_row, 1);
    test::extremes<256>(1, 8);
    test::extremes<2048>(1, 8);
}
