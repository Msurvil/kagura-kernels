#include "check.hpp"

int main() {
    ga::Graph graph;
    const auto a = graph.add_buffer(4);
    const auto b = graph.add_buffer(4);
    const auto c = graph.add_buffer(4);
    const auto constant = graph.add_buffer(4, 1, ga::Storage::read_only);
    using enum ga::Mode;
    CHECK_THROWS(std::invalid_argument, graph.add_op({{constant, read_write}}));
    CHECK_THROWS(std::invalid_argument, graph.add_op({{a, static_cast<ga::Mode>(9)}}));
    CHECK_THROWS(std::invalid_argument, graph.add_op({{a, read}, {b, read_write}}, {{0, 1}}));
    CHECK_THROWS(std::invalid_argument, graph.add_op({{a, write}, {b, write}}, {{0, 1}}));
    CHECK_THROWS(std::out_of_range, graph.add_op({{a, read}}, {{0, 1}}));
    CHECK_THROWS(std::out_of_range, graph.add_op({{ga::View{}, read}}));
    CHECK(graph.op_count() == 0);
    const auto op = graph.add_op({{a, read}, {b, read}, {c, write}}, {{1, 2}});
    const ga::Verifier before(graph);
    CHECK(before.graph().accesses(op)[1].view == b);
    CHECK_THROWS(std::out_of_range, graph.accesses(ga::Op{}));
    CHECK(before.check({}, {0, 1}).reason == ga::Reason::invalid_op);
    CHECK(before.check(op, {1, 3}).reason == ga::Reason::invalid_slot);
    CHECK(before.check(op, {0, 2}).reason == ga::Reason::undeclared);
    CHECK(before.check(op, {2, 1}).reason == ga::Reason::undeclared);
    graph.observe(b);
    CHECK(before.check(op, {1, 2}).safe());
    CHECK(ga::Verifier(graph).check(op, {1, 2}).reason == ga::Reason::lost_input);
    CHECK(!ga::describe(ga::Reason::lost_input).empty());
    return 0;
}
