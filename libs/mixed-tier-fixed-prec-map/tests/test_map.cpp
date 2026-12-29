#include "common.hpp"

#include <type_traits>

static_assert(alignof(fpm::FixedPrecisionMap) >= 64);
static_assert(!std::is_assignable_v<fpm::FixedPrecisionMap&, fpm::FixedPrecisionMap>);

int main() {
    for (std::uint32_t tiers = 1; tiers <= 16; ++tiers) {
        for (std::uint32_t width = 1; width <= 35; ++width) {
            const auto map = test::make_map(3, width, tiers);
            REQUIRE(map.num_layers() == 3);
            REQUIRE(map.num_experts() == width);
            REQUIRE(map.num_tiers() == tiers);
            REQUIRE(map.bits_per_entry() == (tiers <= 4 ? 2 : 4));
            REQUIRE(map.tier_bytes().size() == tiers);
            for (std::uint32_t layer = 0; layer < 3; ++layer) {
                std::uint64_t bytes = 0;
                for (std::uint32_t id = 0; id < width; ++id) {
                    const auto tier = test::reference(layer, id, tiers);
                    REQUIRE(map.lookup(layer, id) == tier);
                    REQUIRE(map.at(layer, id) == tier);
                    bytes += (std::uint64_t{tier} + 1) << 32;
                }
                REQUIRE(map.layer_bytes(layer) == bytes);
            }
        }
    }

    auto builder = test::example();
    const auto before = builder.build();
    const auto copy = before;
    builder.set(1, 2, 0).set(0, 0, 2).set(1, 0, 2).set(1, 0, 1);
    const auto after = builder.build();
    REQUIRE(before.at(1, 2) == 2);
    REQUIRE(before.at(0, 0) == 0);
    REQUIRE(copy.serialize() == before.serialize());
    REQUIRE(after.at(1, 2) == 0);
    REQUIRE(after.at(0, 0) == 2);
    const std::vector<fpm::Change> expected{{{0, 0}, 0, 2}, {{1, 2}, 2, 0}};
    REQUIRE(fpm::diff(before, after) == expected);
    const std::vector<fpm::Change> reversed{{{0, 0}, 2, 0}, {{1, 2}, 0, 2}};
    REQUIRE(fpm::diff(after, before) == reversed);
    REQUIRE(fpm::diff(before, test::example().build()).empty());
    REQUIRE(before.fingerprint() != after.fingerprint());

    auto equal = test::example();
    equal.set_layer_budget(0, 503);
    REQUIRE(before.serialize() == equal.build().serialize());
    constexpr std::array<std::uint64_t, 3> other_costs{0, 3, 501};
    const auto other = fpm::Builder(2, 3, other_costs).build();
    REQUIRE_THROWS(std::invalid_argument, fpm::diff(before, other));
    REQUIRE_THROWS(std::invalid_argument, fpm::diff(other, fpm::Builder(3, 2, other_costs).build()));
    REQUIRE_THROWS(std::invalid_argument, fpm::diff(other, test::make_map(2, 3, 4)));
}
