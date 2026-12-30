#include "check.hpp"

#include <algorithm>

int main() {
    const std::array nodes{A::column, A::all, A::all, A::all, A::blocked};
    std::array edges{glp::Edge{0, 1, 8}, glp::Edge{1, 2, 5}, glp::Edge{1, 3, 5},
                     glp::Edge{2, 3, 2}, glp::Edge{3, 4, 8}};
    const glp::Plan cheaper_split(nodes, edges);
    glp::Workspace scratch(cheaper_split);
    std::array<L, 5> split{};
    CHECK(cheaper_split.solve(split, scratch, O::bytes) == glp::Cost{2, 7});
    CHECK(split == std::array{L::column, L::column, L::column, L::blocked, L::blocked});

    // With both internal cuts costing 10, either end is optimal for both objectives.
    edges[3].bytes = 5;
    const glp::Plan original(nodes, edges);
    std::array<L, 5> reference{};
    CHECK(original.solve(reference, scratch) == glp::Cost{1, 8});
    CHECK(reference == std::array{L::column, L::column, L::column, L::column, L::blocked});

    for (int i = 0; i < 20; ++i) {
        std::rotate(edges.begin(), edges.begin() + 1, edges.end());
        const glp::Plan permuted(nodes, edges);
        std::array<L, 5> out{};
        out.fill(L::blocked);
        CHECK(permuted.solve(out, scratch, O::bytes) == glp::Cost{1, 8});
        CHECK(out == reference);
    }
    edges.fill({0, 1, 0});
    std::array<L, 5> fresh{};
    CHECK(original.solve(fresh, scratch) == glp::Cost{1, 8});
    CHECK(fresh == reference);
    return 0;
}
