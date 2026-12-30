#include "check.hpp"

int main() {
    using enum ga::Mode;
    ga::Graph base;
    const auto arena = base.add_buffer(48);
    const auto x = base.slice(base.slice(arena, 4, 32), 8, 16);
    const auto y = base.add_buffer(16);
    const auto lo = base.slice(arena, 8, 12);
    const auto hi = base.slice(x, 8, 8);
    const auto y_lo = base.slice(y, 0, 8);
    const auto y_hi = base.slice(y, 8, 8);
    const auto op = base.add_op({{x, read}, {y, write}}, {{0, 1}});
    const auto check = [op](const ga::Graph& g) { return ga::Verifier(g).check(op, {0, 1}); };

    auto graph = base;
    graph.add_op({{lo, write}, {y_hi, read}});
    graph.observe(lo);
    graph.observe(y_hi);
    CHECK(check(graph).safe());
    graph.observe(x);
    const auto stale = check(graph);
    CHECK(stale.reason == ga::Reason::lost_input && stale.byte == 8);
    CHECK(stale.witness.index == graph.op_count());

    graph = base;
    graph.add_op({{y, read}});
    graph.add_op({{hi, write}});
    const auto consumer = graph.add_op({{y, read_write}});
    const auto lost = check(graph);
    CHECK(lost.reason == ga::Reason::lost_output && lost.byte == 8 && lost.witness == consumer);

    graph = base;
    graph.add_op({{hi, read_write}});
    CHECK(check(graph).reason == ga::Reason::lost_input);
    graph = base;
    graph.add_op({{hi, write}, {hi, read}});
    CHECK(check(graph).reason == ga::Reason::lost_input);
    graph = base;
    graph.add_op({{lo, write}, {y_lo, read}});
    CHECK(check(graph).reason == ga::Reason::simultaneous_access);

    graph = base;
    graph.add_op({{x, write}});
    graph.add_op({{x, read_write}});
    graph.add_op({{y_hi, write}});
    graph.add_op({{lo, read}, {y_hi, read_write}});
    graph.observe(y_hi);
    CHECK(check(graph).safe());
    graph.observe(y_lo);
    CHECK(check(graph).reason == ga::Reason::lost_output);
    return 0;
}
