#include "check.hpp"

#include <vector>

int main() {
    using enum ga::Mode;
    ga::Graph graph;
    const auto arena = graph.add_buffer(48);
    const auto x = graph.slice(arena, 16, 16);
    const auto y = graph.add_buffer(16);
    const auto before = graph.slice(arena, 0, 16);
    const auto overlap = graph.slice(arena, 31, 2);
    const auto part = graph.slice(y, 15, 1);
    const auto empty_view = graph.slice(y, 5, 0);
    const auto init = graph.add_op({{arena, write}, {empty_view, read}});

    for (auto extra : {ga::Access{x, read}, {overlap, write}, {part, read}, {y, write}}) {
        auto copy = graph;
        const auto op = copy.add_op({{x, read}, {y, write}, extra}, {{0, 1}});
        const auto result = ga::Verifier(copy).check(op, {0, 1});
        CHECK(result.reason == ga::Reason::conflicting_operand && result.witness == op);
    }
    const auto op = graph.add_op({{x, read}, {y, write}, {before, read_write}}, {{0, 1}});
    graph.add_op({{before, read}, {part, read}});
    graph.observe(y);
    CHECK(ga::Verifier(graph).check(op, {0, 1}).safe());

    const auto later = graph.add_op({{x, read}, {y, write}}, {{0, 1}});
    const auto result = ga::Verifier(graph).check(later, {0, 1});
    CHECK(result.reason == ga::Reason::earlier_output_use && result.witness == op);

    graph.observe(overlap);
    const auto crossing = graph.slice(arena, 14, 4);
    const ga::Verifier verifier(graph);
    std::vector<ga::AliasUse> uses;
    verifier.for_each_use(overlap, [&](ga::AliasUse use) { uses.push_back(use); });
    CHECK(uses.size() == 4);
    CHECK(uses[0] == ga::AliasUse{init, arena, write, 0, 2});
    CHECK(uses[1] == ga::AliasUse{op, x, read, 0, 1});
    CHECK(uses[2] == ga::AliasUse{later, x, read, 0, 1});
    CHECK(uses[3] == ga::AliasUse{ga::Op{graph.op_count()}, overlap, read, 0, 2});
    verifier.for_each_use(empty_view, [](ga::AliasUse) { CHECK(false); });
    uses.clear();
    verifier.for_each_use(crossing, [&](ga::AliasUse use) { uses.push_back(use); });
    CHECK(uses.size() == 5);
    CHECK(uses[1] == ga::AliasUse{op, x, read, 2, 2});
    CHECK(uses[2] == ga::AliasUse{op, before, read_write, 0, 2});
    const auto added_later = graph.slice(arena, 0, 1);
    CHECK_THROWS(std::out_of_range, verifier.for_each_use(added_later, [](ga::AliasUse) {}));
    return 0;
}
