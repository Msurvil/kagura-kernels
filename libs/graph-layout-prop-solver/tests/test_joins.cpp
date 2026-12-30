#include "check.hpp"

int main() {
    // Both arms share node 1. Its input must only be charged once.
    const std::array diamond{A::row, A::all, A::all, A::all, A::blocked};
    const glp::Edge edges[]{{3, 4, 8}, {0, 1, 13}, {1, 3, 9}, {1, 2, 9}, {2, 4, 8}};
    const glp::Plan plan(diamond, edges);
    glp::Workspace work(plan);
    std::array<L, diamond.size()> out{};
    CHECK(plan.solve(out, work, O::bytes) == glp::Cost{1, 13});
    CHECK(out == std::array{L::row, L::blocked, L::blocked, L::blocked, L::blocked});

    // Last uses 6, 4, 5 force an insertion between two live digits.
    const std::array branch{A::row | A::column, A::all, A::column | A::blocked,
                            A::column, A::blocked, A::column, A::row};
    const glp::Edge links[]{{0, 6, 50}, {1, 4, 50}, {2, 5, 50}, {2, 3, 1},
                             {0, 2, 2}, {1, 2, 3}, {1, 3, 4}};
    const glp::Plan fork(branch, links);
    glp::Workspace scratch(fork);
    std::array<L, branch.size()> layouts{};
    CHECK(fork.peak_states() == 12);
    CHECK(fork.solve(layouts, scratch, O::bytes) == glp::Cost{3, 9});
    CHECK(layouts == std::array{L::row, L::blocked, L::column, L::column,
                                L::blocked, L::column, L::row});
    return 0;
}
