#include "check.hpp"

namespace test {

ga::Reason decide(ga::Graph graph, ga::View x, ga::View y) {
    const auto op = graph.add_op({{x, ga::Mode::read}, {y, ga::Mode::write}}, {{0, 1}});
    return ga::Verifier(graph).check(op, {0, 1}).reason;
}

} // namespace test

int main() {
    ga::Graph graph;
    CHECK_THROWS(std::invalid_argument, graph.add_buffer(1, 0));
    CHECK_THROWS(std::invalid_argument, graph.add_buffer(1, 12));
    CHECK_THROWS(std::invalid_argument, graph.add_buffer(1, 1, static_cast<ga::Storage>(42)));
    const auto arena = graph.add_buffer(64, 32);
    const auto x = graph.slice(arena, 16, 16);
    const auto y = graph.add_buffer(16, 16);
    const auto weak = graph.add_buffer(16, 8);
    const auto pinned = graph.add_buffer(16, 16, ga::Storage::pinned);
    const auto constant = graph.add_buffer(16, 16, ga::Storage::read_only);
    const auto empty_a = graph.add_buffer(0);
    const auto empty_b = graph.add_buffer(0);
    using enum ga::Reason;
    CHECK(test::decide(graph, x, y) == safe);
    CHECK(test::decide(graph, arena, y) == size_mismatch);
    CHECK(test::decide(graph, x, x) == same_storage);
    CHECK(test::decide(graph, y, x) == partial_output);
    CHECK(test::decide(graph, weak, y) == misaligned);
    const auto shifted = graph.slice(arena, 15, 16);
    CHECK(test::decide(graph, shifted, y) == misaligned);
    CHECK(test::decide(graph, pinned, y) == protected_input);
    CHECK(test::decide(graph, constant, y) == protected_input);
    CHECK(test::decide(graph, x, pinned) == fixed_output);
    CHECK(test::decide(graph, empty_a, empty_b) == empty);
    return 0;
}
