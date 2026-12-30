#include "check.hpp"
#include "gkca/search.hpp"

#include <iterator>

int main() {
    constexpr std::uint32_t axis[]{1, 2, 3};
    const gkca::Grid grid(axis, axis, axis);
    std::uint8_t visited[27]{};
    {
        gkca::Search search(grid, 27, gkca::CoordinateDescent{visited});
        constexpr std::uint32_t path[]{0, 9, 18, 3, 6, 7, 8, 16, 25, 19, 22, 24, 26};
        std::uint32_t count = 0;
        const auto result = search.run([&](gkca::Schedule s) {
            CHECK(count < std::size(path) && s == grid.at(path[count]));
            ++count;
            const int x = static_cast<int>(s.tile_m) - static_cast<int>(s.tile_n);
            const int y = static_cast<int>(s.tile_n) - 3;
            const int z = static_cast<int>(s.unroll) - 2;
            return static_cast<gkca::Cost>(x*x + 10*y*y + z*z);
        });
        CHECK(result.stop == gkca::Stop::local_minimum && count == std::size(path));
        CHECK(result.best && result.best->schedule == grid.at(25));
        CHECK(result.best->cost == 0 && result.best->evaluation == 9);
    }
    {
        gkca::Search search(grid, 27, gkca::CoordinateDescent{visited, 26});
        CHECK(search.next() == grid.at(26));
        const auto result = search.run([](auto) { return 4u; });
        CHECK(result.best && result.best->schedule == grid.at(0));
    }
    // An improvement requiring two simultaneous changes is outside a line search.
    gkca::Search search(grid, 27, gkca::CoordinateDescent{visited});
    const auto result = search.run([&](auto s) { return s == grid.at(26) ? 0u : 1u; });
    CHECK(result.best && result.best->cost == 1 && result.evaluations == 7);
    CHECK(result.stop == gkca::Stop::local_minimum);
    return 0;
}
