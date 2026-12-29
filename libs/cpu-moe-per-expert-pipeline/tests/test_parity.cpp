#include "check.hpp"
#include "../bench/synthetic.hpp"

#include <array>
#include <cmath>

namespace {

void verify(moe::Shape shape, std::span<const unsigned> widths) {
    synthetic::Data data(shape, widths);
    moe::Projections op(shape, data.views);
    data.poison();
    moe::Pool serial(1);
    serial.run(op.work(), moe::Schedule::two_barrier);
    const auto expected = data.bits();
    for (auto bits : expected) {
        test::check(std::isfinite(std::bit_cast<float>(bits)));
    }
    for (unsigned workers : {1, 2, 4, 8, 12}) {
        moe::Pool pool(workers);
        for (unsigned i = 0; i < 10; ++i) {
            data.poison();
            pool.run(op.work(), i % 3 ? moe::Schedule::per_expert : moe::Schedule::two_barrier);
            test::check(data.bits() == expected);
        }
    }
}

} // namespace

int main() {
    ::verify({1, 1, 1, 8, 16}, std::array{1u});
    ::verify({7, 32, 65, 3, 8}, std::array{256u, 32u, 32u});
    std::array<unsigned, 16> widths{};
    widths.fill(37);
    widths[0] = 211;
    ::verify({8, 71, 51, 8, 12}, widths);
}
