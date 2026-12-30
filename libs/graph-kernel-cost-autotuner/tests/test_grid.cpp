#include "check.hpp"
#include "gkca/grid.hpp"

#include <stdexcept>

int main() {
    constexpr std::uint32_t m[]{1, 16, 128}, n[]{2, 5}, u[]{1, 3, 7};
    const gkca::Grid grid(m, n, u);
    CHECK(grid.size() == 18 && grid.rows() == 3);
    std::uint32_t i = 0;
    for (auto row : m) {
        for (auto column : n) {
            for (auto unroll : u) {
                CHECK(grid.at(i++) == gkca::Schedule{row, column, unroll});
            }
        }
    }
    CHECK(test::rejects<std::out_of_range>([&] { (void)grid.at(grid.size()); }));
    constexpr std::uint32_t zero[]{0, 1}, duplicate[]{1, 1}, reversed[]{3, 1};
    CHECK(test::rejects<std::invalid_argument>([&] { gkca::Grid({}, n, u); }));
    CHECK(test::rejects<std::invalid_argument>([&] { gkca::Grid(m, zero, u); }));
    CHECK(test::rejects<std::invalid_argument>([&] { gkca::Grid(m, n, duplicate); }));
    CHECK(test::rejects<std::invalid_argument>([&] { gkca::Grid(reversed, n, u); }));
    return 0;
}
