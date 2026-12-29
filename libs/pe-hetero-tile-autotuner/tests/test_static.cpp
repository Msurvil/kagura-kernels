#include "check.hpp"
#include "pe_tile/splitter.hpp"

#include <algorithm>
#include <cstddef>

namespace test {

void coverage(std::size_t rows, std::size_t align, pe_tile::Team team) {
    pe_tile::HeteroTileSplitter plan(rows, align, team);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < team.p_workers + team.e_workers; ++i) {
        const auto tile = plan.static_tile(i);
        CHECK(tile.begin == cursor);
        CHECK(tile.rows <= rows - cursor);
        CHECK(tile.empty() || tile.begin % align == 0);
        CHECK(tile.end() == rows || tile.rows % align == 0);
        CHECK(plan.static_tile(i).rows == tile.rows);
        cursor = tile.end();
    }
    CHECK(cursor == rows);
}

double slowest(std::size_t blocks, std::size_t workers, double rate) {
    return std::ceil(static_cast<double>(blocks) / static_cast<double>(workers)) / rate;
}

void optimal(std::size_t blocks, pe_tile::Team team) {
    const auto [p, e, ratio] = team;
    pe_tile::HeteroTileSplitter plan(blocks * 16, 16, team);
    double actual = 0.0;
    for (std::size_t i = 0; i < p + e; ++i) {
        const double count = static_cast<double>(plan.static_tile(i).rows / 16);
        actual = std::max(actual, count / (i < p ? ratio : 1.0));
    }

    // Independent oracle: try every possible aggregate P block count.
    double best = static_cast<double>(blocks);
    for (std::size_t k = 0; k <= blocks; ++k) {
        best = std::min(best, std::max(test::slowest(k, p, ratio),
                                       test::slowest(blocks - k, e, 1.0)));
    }
    CHECK(test::close(actual, best));
}

} // namespace test

int main() {
    for (std::size_t p = 0; p <= 5; ++p) {
        for (std::size_t e = 0; e <= 5; ++e) {
            if (p + e == 0) {
                continue;
            }
            for (double r : {1.0, 1.1, 1.5, 1.99, 2.0, 2.5, 3.75, 4.0}) {
                const pe_tile::Team team{p, e, r};
                for (std::size_t align : {1, 3, 16, 32}) {
                    for (std::size_t n = 0; n < 261; ++n) {
                        test::coverage(n, align, team);
                    }
                }
                if (p && e) {
                    for (std::size_t n = 0; n < 120; ++n) {
                        test::optimal(n, team);
                    }
                }
            }
        }
    }
    pe_tile::HeteroTileSplitter exact(2304, 16, {2, 2, 2.0});
    CHECK(exact.static_tile(0).rows == 768);
    CHECK(exact.static_tile(3).rows == 384);
}
