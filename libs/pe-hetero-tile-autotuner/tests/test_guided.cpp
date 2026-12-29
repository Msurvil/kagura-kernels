#include "check.hpp"
#include "pe_tile/splitter.hpp"

#include <array>
#include <limits>

int main() {
    pe_tile::HeteroTileSplitter example(9600, 16, {2, 2, 2.0});
    CHECK(example.claim(0).rows == 1600);
    example.reset();
    CHECK(example.claim(3).rows == 800);

    for (const auto team : {pe_tile::Team{3, 2, 2.5}, pe_tile::Team{0, 5, 1.8},
                            pe_tile::Team{5, 0, 1.0}, pe_tile::Team{1, 4, 4.0}}) {
        for (std::size_t align : {1, 7, 16, 32}) {
            for (std::size_t rows : {0, 1, 16, 31, 33, 101, 2304, 5119, 5120, 100003}) {
                pe_tile::HeteroTileSplitter plan(rows, align, team);
                for (int round = 0; round < 3; ++round) {
                    plan.reset();
                    std::array<std::size_t, 5> previous{};
                    previous.fill(std::numeric_limits<std::size_t>::max());
                    std::size_t cursor = 0;
                    // Mixed requests, then only one worker draining the pool.
                    for (std::size_t k = 0; cursor < rows; ++k) {
                        const std::size_t slot = round == 0 ? k % 5 : (round == 1 ? 0 : 4);
                        const auto tile = plan.claim(slot);
                        CHECK(!tile.empty() && tile.rows <= previous[slot]);
                        CHECK(tile.begin == cursor && tile.begin % align == 0);
                        CHECK(tile.rows <= rows - cursor);
                        CHECK(tile.end() == rows || tile.rows % align == 0);
                        previous[slot] = tile.rows;
                        cursor = tile.end();
                    }
                    CHECK(cursor == rows);
                    for (std::size_t slot = 0; slot < 5; ++slot) {
                        CHECK(plan.claim(slot).empty());
                    }
                }
            }
        }
    }
}
