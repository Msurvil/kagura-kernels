#include "check.hpp"
#include "gkca/search.hpp"

#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

int main() {
    constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
    constexpr std::uint32_t unit[]{limit}, rows[]{1, 2};
    std::vector<std::uint32_t> values(65538);
    std::iota(values.begin(), values.end(), 1u);
    const gkca::Grid::Axis axis(values);
    CHECK(test::rejects<std::invalid_argument>([&] {
        gkca::Grid(unit, axis.first(65536), axis.first(65536));
    }));
    const gkca::Grid huge(unit, axis.first(65535), axis.first(65537));
    CHECK(huge.size() == limit);
    CHECK(huge.at(limit - 1) == gkca::Schedule{limit, 65535, 65537});
    CHECK(test::rejects<std::out_of_range>([&] { (void)huge.at(limit); }));
    gkca::Arm arms[2];
    {
        gkca::Search search(huge, 1000, gkca::Bandit{arms, limit, limit});
        const auto result = search.run([&](auto s) {
            CHECK(s.tile_m == limit && s.tile_n <= 65535 && s.unroll <= 65537);
            return limit;
        });
        CHECK(result.stop == gkca::Stop::budget && result.best && result.best->cost == limit);
    }
    // Shifting the running sum by 16 before division would overflow after 65536 pulls.
    const gkca::Grid wide(rows, axis, unit);
    gkca::Search search(wide, wide.size(), gkca::Bandit{arms, 0, 0});
    unsigned first = 0, second = 0;
    const auto result = search.run([&](auto point) {
        if (point.tile_m == 1) {
            ++first;
            if (first == 65538) {
                CHECK(second == 65538);
            }
            return first == 65537 ? limit : limit - 3;
        }
        ++second;
        if (second == 2) {
            CHECK(first == 65537);
        }
        return limit - 3;
    });
    CHECK(result.stop == gkca::Stop::exhausted && result.evaluations == wide.size());
    CHECK(first == second && result.best && result.best->cost == limit - 3);
    return 0;
}
