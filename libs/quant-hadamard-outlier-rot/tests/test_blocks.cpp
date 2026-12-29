#include "test_support.hpp"

#include <algorithm>

namespace {

template<class T>
void check_blocks(std::size_t n, std::size_t block, qhr::Backend backend) {
    const qhr::Plan<T> plan(n, block, 715, backend);
    test::check(plan.dimension() == n && plan.block_size() == block);
    const auto input = test::samples<T>(n);
    auto expected = input;
    qhr::Plan<T>(n, 1, 715, qhr::Backend::scalar).forward(expected);
    const qhr::Plan<T> local(block, 0, std::nullopt, qhr::Backend::scalar);
    for (std::size_t base = 0; base < n; base += block) {
        local.forward(std::span<T>(expected).subspan(base, block));
    }
    auto row = input;
    plan.forward(row);
    test::check(row == expected);
    plan.inverse(row);
    test::check(test::distance(row, input) < 1e-5);

    // An impulse at the first or last channel of a block must stay inside.
    for (std::size_t index : {block - 1, block, n - 1}) {
        std::fill(row.begin(), row.end(), T{0});
        row[index] = T{1};
        plan.forward(row);
        for (std::size_t j = 0; j < n; ++j) {
            test::check((row[j] != 0) == (j / block == index / block));
        }
    }
}

} // namespace

int main() {
    for (auto backend : test::backends) {
        ::check_blocks<float>(5120, 128, backend);
        ::check_blocks<double>(2304, 128, backend);
        ::check_blocks<float>(24, 8, backend);
        ::check_blocks<double>(15, 1, backend);
    }
}
