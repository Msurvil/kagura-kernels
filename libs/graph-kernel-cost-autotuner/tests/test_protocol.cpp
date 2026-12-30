#include "check.hpp"
#include "gkca/search.hpp"

#include <stdexcept>

int main() {
    constexpr std::uint32_t axis[]{1, 2}, unit[]{1};
    const gkca::Grid grid(axis, axis, unit);
    std::uint8_t seen[5]{0, 0, 0, 0, 123};
    gkca::Arm arms[2];
    CHECK(test::rejects<std::invalid_argument>([&] {
        gkca::Search(grid, 1, gkca::CoordinateDescent{seen, 4});
    }));
    CHECK(test::rejects<std::invalid_argument>([&] {
        gkca::Search(grid, 1, gkca::CoordinateDescent{{seen, 3}});
    }));
    CHECK(test::rejects<std::invalid_argument>([&] {
        gkca::Search(grid, 1, gkca::Bandit{{arms, 1}});
    }));
    {
        gkca::Search a(grid, 0, gkca::CoordinateDescent{seen});
        gkca::Search b(grid, 0, gkca::Bandit{arms});
        for (auto* search : {&a, &b}) {
            CHECK(!search->next() && !search->observe(0));
            CHECK(search->result().stop == gkca::Stop::budget);
            CHECK(!search->result().best && search->result().evaluations == 0);
        }
    }
    {
        gkca::Search search(grid, 2, gkca::CoordinateDescent{seen});
        CHECK(search.next() == grid.at(0) && search.next() == grid.at(0));
        CHECK(search.observe(std::nullopt));
        CHECK(search.result().stop == gkca::Stop::running && !search.result().best);
        CHECK(search.next() == grid.at(2));
        CHECK(test::rejects<int>([&] {
            search.run([](auto) -> gkca::Cost { throw 1; });
        }));
        CHECK(search.next() == grid.at(2));
        const auto result = search.run([](auto) { return 3u; });
        CHECK(result.stop == gkca::Stop::budget && result.evaluations == 2);
        CHECK(result.best && result.best->cost == 3 && result.best->evaluation == 2);
        CHECK(!search.observe(0) && search.result().best->cost == 3);
        CHECK(seen[0] && !seen[1] && seen[2] && !seen[3] && seen[4] == 123);
    }
    const gkca::Grid single(unit, unit, unit);
    gkca::Search a(single, 1, gkca::CoordinateDescent{seen});
    gkca::Search b(single, 1, gkca::Bandit{arms});
    for (auto* search : {&a, &b}) {
        CHECK(search->next() == single.at(0));
        CHECK(search->observe(std::nullopt) && !search->result().best);
        CHECK(search->result().stop == gkca::Stop::exhausted);
    }
    return 0;
}
