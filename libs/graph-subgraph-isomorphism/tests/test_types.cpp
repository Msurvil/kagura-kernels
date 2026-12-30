#include "check.hpp"

int main() {
    constexpr auto any = gsi::any_type;
    constexpr auto high = UINT32_MAX - 1;
    const gsi::Graph host({{7, 16}, {7, 32}, {9, 16}, {7, 16}, {high, high}},
                          {{0, 2}, {1, 2}, {3, 2}});
    gsi::Matcher matcher(5, 2);
    CHECK(matcher.count(host, gsi::Graph({{7, 16}})) == 2);
    CHECK(matcher.count(host, gsi::Graph({{7, any}})) == 3);
    CHECK(matcher.count(host, gsi::Graph({{any, 16}})) == 3);
    CHECK(matcher.count(host, gsi::Graph({{any, any}})) == 5);
    CHECK(matcher.count(host, gsi::Graph({{9, 32}})) == 0);
    CHECK(matcher.count(host, gsi::Graph({{high, high}})) == 1);
    CHECK(matcher.count(host, gsi::Graph({{any, 16}, {9, any}}, {{0, 1}})) == 2);
    CHECK(matcher.count(host, gsi::Graph({{7, any}, {9, 16}}, {{1, 0}})) == 0);
    return 0;
}
