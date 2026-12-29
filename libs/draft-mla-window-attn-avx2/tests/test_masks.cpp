#include "test_support.hpp"

int main() {
    tests::Example<float> ex({7, 9, 7, 5, 1, 1, 1});
    std::fill(ex.k.begin(), ex.k.end(), 0.0f);
    for (std::size_t t = 0; t < 7; ++t) {
        ex.v[(7 + t) % 9] = static_cast<float>(t + 1);
    }

    // With uniform scores and values 1..n, each answer is (n+1)/2.
    const auto check_means = [&](std::array<float, 5> expected) {
        ex.compare();
        for (std::size_t i = 0; i < expected.size(); ++i) {
            tests::check(std::abs(ex.out[i] - expected[i]) < 1e-6f, "mask mean");
        }
    };
    check_means({2, 2.5f, 3, 3.5f, 4});
    ex.c.mask = dm::Mask::bidirectional_block;
    check_means({4, 4, 4, 4, 4});
    ex.c.block_size = 2;
    check_means({2.5f, 2.5f, 3.5f, 3.5f, 4});
    ex.c.block_size = 1;
    check_means({2, 2.5f, 3, 3.5f, 4});
    ex.c.block_size = std::numeric_limits<std::size_t>::max();
    check_means({4, 4, 4, 4, 4});

    // Perturb the last draft. Earlier blocks must be unchanged.
    ex.c.block_size = 3;
    ex.run();
    const auto before = ex.out;
    ex.v[4] = 10000;
    ex.run();
    tests::check(std::equal(before.begin(), before.begin() + 3, ex.out.begin()), "future leak");
    tests::check(ex.out[3] > 1000 && ex.out[4] > 1000, "missing same-block dependency");
}
