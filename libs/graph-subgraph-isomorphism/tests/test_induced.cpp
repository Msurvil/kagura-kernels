#include "check.hpp"

int main() {
    constexpr gsi::Node x{1, 32};
    const gsi::Graph triangle({x, x, x}, {{0, 1}, {1, 2}, {0, 2}});
    const gsi::Graph path({x, x, x}, {{0, 1}, {1, 2}});
    const gsi::Graph pair({x, x});
    const gsi::Graph cycle({x, x, x}, {{0, 1}, {1, 2}, {2, 0}});
    const gsi::Options exact{.induced = true};
    gsi::Matcher matcher(3, 3);
    CHECK(matcher.count(triangle, path) == 1);
    CHECK(matcher.count(triangle, path, exact) == 0);
    CHECK(matcher.count(triangle, pair) == 6);
    CHECK(matcher.count(path, pair, exact) == 2);
    CHECK(matcher.count(triangle, pair, exact) == 0);
    CHECK(matcher.count(cycle, cycle, exact) == 3);
    CHECK(matcher.count(cycle, path, exact) == 0);
    CHECK(matcher.count(path, gsi::Graph({x, x}, {{0, 1}}), exact) == 2);
    return 0;
}
