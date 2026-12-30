#include "check.hpp"

#include <stdexcept>
#include <vector>

int main() {
    constexpr gsi::Node x{0, 0};
    const gsi::Graph empty({});
    const gsi::Graph one({x});
    const gsi::Graph two({x, x});
    const gsi::Graph wild({{0, gsi::any_type}});
    gsi::Matcher matcher(2, 2);
    CHECK(gsi::Matcher(0, 0).for_each(empty, empty, [](gsi::Mapping ids) {
        CHECK(ids.empty());
        return true;
    }) == 1);
    CHECK(matcher.count(one, empty) == 1);
    CHECK(matcher.count(empty, one) == 0);
    CHECK(matcher.count(one, two) == 0);
    CHECK(matcher.count(one, gsi::Graph({x}, {{0, 0}})) == 0);
    CHECK(test::throws<std::out_of_range>([&] { one.node(1); }));
    CHECK(test::throws<std::out_of_range>([&] { empty.inputs(0); }));
    CHECK(test::throws<std::out_of_range>([&] { one.outputs(UINT32_MAX); }));
    CHECK(test::throws<std::out_of_range>([&] { gsi::Graph({x}, {{0, 1}}); }));
    CHECK(test::throws<std::out_of_range>([&] { gsi::Graph({x}, {{UINT32_MAX, 0}}); }));
    CHECK(test::throws<std::invalid_argument>([&] { matcher.count(wild, one); }));
    CHECK(test::throws<std::length_error>([&] { gsi::Matcher(1, 2).count(two, one); }));
    CHECK(test::throws<std::length_error>([&] { gsi::Matcher(2, 1).count(two, two); }));
    CHECK(test::throws<std::length_error>([] { gsi::Matcher(UINT32_MAX, 1); }));
    CHECK(test::throws<std::length_error>([] { gsi::Matcher(1, SIZE_MAX); }));
    CHECK(matcher.count(two, one) == 2);

    // A deep, uniquely typed chain exercises the explicit search stack.
    constexpr gsi::NodeId length = 2048;
    std::vector<gsi::Node> nodes;
    std::vector<gsi::Edge> edges;
    for (gsi::NodeId i = 0; i < length; ++i) {
        nodes.push_back({i, 32});
        if (i > 0) {
            edges.push_back({i - 1, i});
        }
    }
    const gsi::Graph chain(nodes, edges);
    CHECK(gsi::Matcher(length, length).count(chain, chain) == 1);
    return 0;
}
