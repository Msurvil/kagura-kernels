#include "check.hpp"

int main() {
    ga::Graph graph;
    const auto root = graph.add_buffer(128);
    const auto other = graph.add_buffer(128);
    const auto middle = graph.slice(root, 16, 64);
    const auto inner = graph.slice(middle, 8, 24);
    const auto last = graph.slice(root, 48, 80);
    CHECK(graph.region(inner) == ga::Region{graph.region(root).storage, 24, 24});
    CHECK(graph.region(inner) == graph.region(graph.slice(root, 24, 24)));
    CHECK(graph.overlaps(middle, inner));
    CHECK(graph.overlaps(inner, middle));
    CHECK(graph.overlaps(middle, last));
    CHECK(!graph.overlaps(inner, last));
    CHECK(!graph.overlaps(other, middle));
    CHECK(!graph.overlaps(graph.slice(inner, 6, 0), inner));
    CHECK(!graph.overlaps(graph.slice(inner, 24, 0), last));
    CHECK_THROWS(std::out_of_range, graph.slice(middle, 63, 2));
    CHECK_THROWS(std::out_of_range, graph.slice(inner, 25, 0));
    CHECK_THROWS(std::out_of_range, graph.region(ga::View{}));
    CHECK_THROWS(std::out_of_range, graph.observe(ga::View{}));
    return 0;
}
