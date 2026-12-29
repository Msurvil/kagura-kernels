#include "check.hpp"

namespace test {

template<std::size_t N>
void known_sums() {
    // Two rows, three tokens, two blocks per input vector.
    xmm_lut::PackedBlock<N> w[4]{};
    xmm_lut::Keys keys{};
    keys.fill(0x55);
    CHECK(xmm_lut::pack(keys, w[0]));
    keys.fill(0xaa);
    CHECK(xmm_lut::pack(keys, w[1]));
    keys.fill(0);
    keys[31] = 0xff;
    CHECK(xmm_lut::pack(keys, w[3]));
    xmm_lut::Q8 x[6]{};
    x[0].values.fill(255);
    x[1].values.fill(1);
    x[3].values[248] = 133;
    x[3].values[249] = 5;
    x[3].values[254] = 193;
    x[4].values.fill(42);
    x[5].values.fill(42);
    xmm_lut::Result out[6]{};
    CHECK(xmm_lut::gemv<N>({2, 2, 3}, w, x, out,
          {xmm_lut::Backend::scalar, xmm_lut::Dot::automatic, 0.125f}) == xmm_lut::Status::ok);
    constexpr int expected[6] = {65024, -331, 0, 0, -65, 0};
    for (int i = 0; i < 6; ++i) {
        CHECK(out[i].sum == expected[i]);
        CHECK(out[i].scaled == expected[i] * 0.125f);
    }
}

} // namespace test

int main() {
    test::known_sums<256>();
    test::known_sums<2048>();
}
