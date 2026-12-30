#include "check.hpp"

#include <iterator>
#include <random>

namespace test {

void affine_parity(std::mt19937_64& rng) {
    using namespace symshape;
    for (int trial = 0; trial < 10000; ++trial) {
        const Int b = rng() % 64, s = rng() % 64, h = rng() % 64;
        const Int p = static_cast<Int>(rng() % 101) - 50;
        const Int q = static_cast<Int>(rng() % 101) - 50;
        const Int r = static_cast<Int>(rng() % 101) - 50;
        const Dim expression = p * (B - H + 4) + q * (S + H) - r;
        const Int reference = p * (b - h + 4) + q * (s + h) - r;
        const auto actual = expression.resolve({b, s, h});
        if (reference < 0) CHECK(test::failed(actual, Error::negative_extent));
        else CHECK(actual && actual.value == reference);

        // x*(y+1) - y*x = x even when both products need two words.
        const Int x = static_cast<Int>(rng() >> 1);
        const Int y = static_cast<Int>(rng() >> 1) & ~Int{1};
        const auto wide = Dim{x, -y, 0, 0}.resolve({y + 1, x, 0});
        CHECK(wide && wide.value == x);
    }
}

void broadcast_parity(std::mt19937_64& rng) {
    using namespace symshape;
    const Dim choices[]{B, S, H, 1, 1, 0, 3, 2 * B + S, S + 1, H + 2};
    for (int trial = 0; trial < 10000; ++trial) {
        const Int b = rng() % 5, s = rng() % 5, h = rng() % 5;
        const Int values[]{b, s, h, 1, 1, 0, 3, 2 * b + s, s + 1, h + 2};
        const std::size_t m = rng() % (max_rank + 1), n = rng() % (max_rank + 1);
        const auto rank = (std::max)(m, n);
        std::array<Dim, max_rank> left{}, right{};
        std::array<Int, max_rank> expected{};
        bool compatible = true;
        for (std::size_t k = 0; k < rank; ++k) {
            const auto i = rng() % std::size(values), j = rng() % std::size(values);
            if (k < m) left[m - k - 1] = choices[i];
            if (k < n) right[n - k - 1] = choices[j];
            const Int a = k < m ? values[i] : 1, c = k < n ? values[j] : 1;
            if (c != 1 && a != 1 && c != a) compatible = false;
            expected[rank - k - 1] = c == 1 ? a : c;
        }
        const auto plan = symshape::broadcast({left.data(), m}, {right.data(), n});
        if (!plan) {
            CHECK(!compatible && plan.error == Error::incompatible);
            continue;
        }
        const auto actual = plan.value.resolve({b, s, h});
        if (!compatible) {
            CHECK(!actual && actual.error == Error::incompatible);
            continue;
        }
        CHECK(actual && actual.value.extents().size() == rank);
        for (std::size_t i = 0; i < rank; ++i) {
            CHECK(actual.value.extents()[i] == expected[i]);
            const auto inferred = plan.value.axes()[i].inferred();
            if (inferred) {
                const auto resolved = inferred->resolve({b, s, h});
                CHECK(resolved && resolved.value == expected[i]);
            }
        }
    }
}

} // namespace test

int main() {
    std::mt19937_64 rng{0xb57a9};
    test::affine_parity(rng);
    test::broadcast_parity(rng);
    return 0;
}
