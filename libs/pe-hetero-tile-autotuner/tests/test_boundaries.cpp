#include "check.hpp"
#include "pe_tile/splitter.hpp"

#include <array>
#include <limits>

int main() {
    using pe_tile::HeteroTileSplitter;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    CHECK(test::rejects([] { HeteroTileSplitter plan(0, 0, {1, 0, 1.0}); }));
    CHECK(test::rejects([] { HeteroTileSplitter plan(8, 4, {0, 0, 1.0}); }));
    CHECK(test::rejects([] { HeteroTileSplitter plan(8, 4, {limit, 1, 1.0}); }));
    for (double r : {0.99, 4.01, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
        CHECK(test::rejects([&] { HeteroTileSplitter plan(8, 4, {1, 1, r}); }));
    }

    HeteroTileSplitter sparse(1, 16, {limit - 1, 1, 1.0});
    CHECK(sparse.static_tile(0).rows == 1);
    CHECK(sparse.static_tile(limit - 1).empty());
    CHECK(sparse.claim(limit).empty());
    CHECK(sparse.claim(limit - 1).rows == 1);

    for (auto align : std::array<std::size_t, 5>{1, 3, 32, limit / 2, limit}) {
        for (auto n : {limit - 1, limit}) {
            for (auto team : {pe_tile::Team{1, 0, 4.0}, pe_tile::Team{0, 1, 1.0},
                              pe_tile::Team{3, 5, 2.5}, pe_tile::Team{1, 1, 4.0}}) {
                HeteroTileSplitter plan(n, align, team);
                const auto count = team.p_workers + team.e_workers;
                CHECK(plan.static_tile(count).empty());
                CHECK(plan.claim(count).empty());
                std::size_t cursor = 0;
                for (std::size_t i = 0; i < count; ++i) {
                    const auto tile = plan.static_tile(i);
                    CHECK(tile.begin == cursor && tile.rows <= n - cursor);
                    cursor = tile.end();
                }
                CHECK(cursor == n);
                cursor = 0;
                for (std::size_t i = 0; cursor < n; ++i) {
                    const auto tile = plan.claim(i % count);
                    CHECK(tile.begin == cursor && tile.begin % align == 0);
                    CHECK(tile.rows > 0 && tile.rows <= n - cursor);
                    cursor = tile.end();
                }
                CHECK(plan.claim(0).empty());
            }
        }
    }
}
