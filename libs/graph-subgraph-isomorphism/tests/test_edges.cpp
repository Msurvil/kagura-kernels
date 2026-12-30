#include "check.hpp"

int main() {
    constexpr gsi::Node a{2, 8}, b{3, 8};
    const gsi::Graph host({a, b, b, b, b, b, b},
                          {{0, 1, 2}, {0, 1, 1}, {0, 1, 1}, {0, 2, 1}, {2, 0, UINT32_MAX},
                           {0, 2, 2}, {1, 1, 4}, {2, 2, 4}, {2, 2, 4}});
    gsi::Matcher matcher(7, 3);
    CHECK(host.edge_count() == 9);
    CHECK((host.outputs(0)[0] == gsi::Arc{1, 1}));
    CHECK((host.inputs(0)[0] == gsi::Arc{2, UINT32_MAX}));
    CHECK(matcher.count(host, gsi::Graph({a, b}, {{0, 1, 1}})) == 2);
    CHECK(matcher.count(host, gsi::Graph({a, b}, {{0, 1, 1}, {0, 1, 1}})) == 1);
    CHECK(matcher.count(host, gsi::Graph({a, b}, {{0, 1, 2}, {0, 1, 2}})) == 0);
    CHECK(matcher.count(host, gsi::Graph({a, b}, {{0, 1, 2}, {1, 0, UINT32_MAX}})) == 1);
    CHECK(matcher.count(host, gsi::Graph({b}, {{0, 0, 4}})) == 2);
    CHECK(matcher.count(host, gsi::Graph({b}, {{0, 0, 4}}), {.induced = true}) == 1);
    CHECK(matcher.count(host, gsi::Graph({a, b, b}, {{0, 1, 2}, {0, 2, 2}})) == 2);
    return 0;
}
