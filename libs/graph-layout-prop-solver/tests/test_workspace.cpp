#include "check.hpp"

int main() {
    const std::array nodes{A::all, A::row | A::blocked, A::column};
    const glp::Edge edges[]{{0, 2, 5}, {1, 2, 9}};
    const glp::Plan plan(nodes, edges, {6, 10});
    CHECK(plan.peak_states() == 6 && plan.trace_entries() == 10);
    CHECK(::test::throws<std::length_error>([&] { glp::Plan p(nodes, edges, {5, 10}); }));
    CHECK(::test::throws<std::length_error>([&] { glp::Plan p(nodes, edges, {6, 9}); }));
    CHECK(::test::throws<std::invalid_argument>([&] { glp::Plan p(nodes, {}, {0, 10}); }));

    glp::Workspace exact(plan);
    std::array<L, 3> out{};
    CHECK(plan.solve(out, exact) == glp::Cost{1, 9});
    CHECK(out == std::array{L::column, L::row, L::column});

    const std::array more{A::all, A::all, A::all, A::all, A::all};
    const glp::Edge chain[]{{0, 1, 4}, {1, 2, 6}, {2, 3, 7}, {3, 4, 1}};
    const glp::Plan narrow(more, chain);
    glp::Workspace deep(narrow);
    CHECK(narrow.peak_states() == 3 && narrow.trace_entries() == 13);
    std::array<L, 5> other{};
    CHECK(::test::throws<std::length_error>([&] { (void)plan.solve(out, deep); }));
    CHECK(::test::throws<std::length_error>([&] { (void)narrow.solve(other, exact); }));
    CHECK(narrow.solve(other, deep) == glp::Cost{});
    return 0;
}
