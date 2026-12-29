#include "check.hpp"

#include <array>
#include <limits>

int main() {
    namespace sq = swiglu_q8;
    using Limits = std::numeric_limits<float>;
    constexpr float top = Limits::max();
    constexpr float unit = Limits::denorm_min();
    constexpr float inf = Limits::infinity();
    std::array<float, 32> gate{}, up{}, tmp{};
    std::array<sq::Block, 1> out{}, gold{}, other{};
    const sq::Batch batch{1, 32, gate, up};
    test::Errors errors;
    for (auto mode : test::modes) {
        const auto check = [&] {
            test::require(sq::reference(batch, gold, mode));
            test::require(sq::fused(batch, out, mode));
            test::require(sq::unfused(batch, other, tmp, mode));
            test::verify(out[0], gold[0], errors);
            test::require(test::identical(out[0], other[0]));
            for (float v : tmp) {
                test::require(std::isfinite(v));
            }
        };
        gate.fill(-0.0f);
        up.fill(top);
        check();
        test::require(out[0].d == 0 && out[0].bsums[0] == 0 && out[0].bsums[1] == 0);
        for (int i = 0; i < 32; ++i) {
            test::require(out[0].qs[i] == 0 && out[0].uq[i] == 128);
        }

        gate.fill(top);
        for (int i = 0; i < 32; ++i) {
            up[i] = i < 16 ? top : -top;
        }
        check();
        test::require(out[0].bsums[0] == 2032 && out[0].bsums[1] == -2032);
        test::require(tmp[0] == (mode == sq::Precision::bf16 ? 0x1.fep127f : top));
        up.fill(2.0f);
        for (float x : {unit, 63 * unit, 64 * unit, 190 * unit, Limits::min(), -Limits::min()}) {
            gate.fill(x);
            check();
            if (x == unit && mode == sq::Precision::fp32) {
                test::require(out[0].d == unit && out[0].qs[0] == 1);
            }
        }
        up.fill(top);
        for (float x : {-90.0f, -128.0f, -160.0f, -196.0f, -208.0f, -top}) {
            gate.fill(x);
            check();
            if (x == -128.0f) {
                test::require(tmp[0] < 0.0f && out[0].qs[0] == -127);
            }
        }
        gate.fill(1.0f);
        up.fill(1.0f);
        gate[1] = inf;
        gate[2] = -inf;
        gate[3] = Limits::quiet_NaN();
        up[4] = inf;
        up[5] = -inf;
        up[6] = Limits::quiet_NaN();
        check();
        for (int i = 1; i <= 6; ++i) {
            test::require(tmp[i] == 0 && out[0].qs[i] == 0);
        }
    }
}
