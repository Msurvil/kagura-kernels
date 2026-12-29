#include "check.hpp"

#include <array>
#include <limits>

int main() {
    namespace sq = swiglu_q8;
    alignas(32) std::array<float, 66> gate{}, up{}, tmp{};
    alignas(32) std::array<sq::Block, 4> blocks{};
    gate.fill(2);
    up.fill(1);
    tmp.fill(9);
    const auto g = std::span(gate).subspan(1, 64);
    const auto u = std::span(up).subspan(1, 64);
    const auto out = std::span(blocks).subspan(1, 2);
    const auto work = std::span(tmp).subspan(1, 64);
    const sq::Batch valid{2, 32, g, u};
    const auto reject = [&](sq::Batch batch, std::span<sq::Block> dst,
                            sq::Precision mode = sq::Precision::fp32) {
        test::require(!sq::fused(batch, dst, mode));
        test::require(!sq::reference(batch, dst, mode));
        test::require(!sq::unfused(batch, dst, work, mode));
    };
    reject({0, 32, g, u}, out);
    reject({9, 32, g, u}, out);
    reject({1, 0, g, u}, out);
    reject({1, 33, g, u}, out);
    reject({8, std::numeric_limits<std::size_t>::max() - 31, g, u}, out);
    reject({2, 32, g.first(63), u}, out);
    reject({2, 32, g, u.first(63)}, out);
    reject(valid, out.first(1));
    reject(valid, out, static_cast<sq::Precision>(77));
    test::require(!sq::unfused(valid, out, work.first(63)));
    test::require(!sq::unfused(valid, out, std::span(gate).first(64)));
    test::require(!sq::unfused(valid, out, u));
    for (const auto& block : blocks) {
        test::require(test::identical(block, {}));
    }
    for (float v : tmp) {
        test::require(v == 9);
    }
    test::require(sq::fused(valid, out));
    test::require(out[0].d > 0 && out[1].d > 0);
    test::require(sq::unfused(valid, out, work));
    test::require(sq::reference(valid, out));
    test::require(sq::fused({2, 32, g, g}, out));
    test::require(test::identical(blocks.front(), {}) && test::identical(blocks.back(), {}));
    test::require(tmp.front() == 9 && tmp.back() == 9);
    test::require(gate.front() == 2 && up.back() == 1);
}
