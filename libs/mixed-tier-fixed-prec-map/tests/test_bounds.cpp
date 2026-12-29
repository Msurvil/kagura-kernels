#include "common.hpp"

int main() {
    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    constexpr auto max_cost = std::numeric_limits<std::uint64_t>::max();
    constexpr std::array<std::uint64_t, 3> costs{2, 4, 8};
    REQUIRE_THROWS(std::invalid_argument, fpm::Builder(0, 1, costs));
    REQUIRE_THROWS(std::invalid_argument, fpm::Builder(1, 0, costs));
    REQUIRE_THROWS(std::invalid_argument, fpm::Builder(max, 2, costs));
    REQUIRE_THROWS(std::invalid_argument, fpm::Builder(65536, 65536, costs));
    REQUIRE_THROWS(std::invalid_argument, fpm::Builder(1, 1, {}));
    REQUIRE_THROWS(std::invalid_argument, fpm::Builder(1, 1, std::array<std::uint64_t, 17>{}));

    fpm::Builder builder(2, 3, costs, 8);
    REQUIRE_THROWS(std::out_of_range, builder.set(2, 0, 0));
    REQUIRE_THROWS(std::out_of_range, builder.set(0, 3, 0));
    REQUIRE_THROWS(std::out_of_range, builder.set(max, max, 0));
    REQUIRE_THROWS(std::out_of_range, builder.set(0, 0, 3));
    REQUIRE_THROWS(std::out_of_range, builder.set(0, 0, 256));
    REQUIRE_THROWS(std::out_of_range, builder.set_layer_budget(2, 0));
    REQUIRE(builder.build().layer_bytes(0) == 6);
    builder.set(1, 2, 1);
    const auto exact = builder.build();
    REQUIRE(exact.layer_bytes(1) == 8);
    REQUIRE_THROWS(std::out_of_range, exact.layer_bytes(2));
    REQUIRE_THROWS(std::out_of_range, exact.at(0, 3));
    REQUIRE_THROWS(std::out_of_range, exact.at(2, 0));
    REQUIRE_THROWS(std::out_of_range, exact.at(max, max));

    builder.set(0, 2, 2);
    REQUIRE_THROWS(std::length_error, builder.build());
    builder.set_layer_budget(0, 12);
    REQUIRE(builder.build().layer_bytes(0) == 12);
    builder.set_layer_budget(1, 7);
    REQUIRE_THROWS(std::length_error, builder.build());
    builder.set(1, 2, 0);
    REQUIRE(builder.build().layer_bytes(1) == 6);

    constexpr std::array<std::uint64_t, 3> extremes{max_cost, 0, 1};
    fpm::Builder overflow(1, 2, extremes);
    REQUIRE_THROWS(std::length_error, overflow.build());
    overflow.set(0, 1, 2);
    REQUIRE_THROWS(std::length_error, overflow.build());
    overflow.set(0, 1, 1);
    REQUIRE(overflow.build().layer_bytes(0) == max_cost);
    overflow.set_layer_budget(0, 0).set(0, 0, 1);
    REQUIRE(overflow.build().layer_bytes(0) == 0);
}
