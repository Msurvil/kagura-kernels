#include "check.hpp"

#include <limits>
#include <vector>

int main() {
    constexpr std::size_t n = 25000;
    std::vector<A> nodes(n, A::all);
    nodes.front() = A::row;
    nodes.back() = A::column;
    std::vector<glp::Edge> edges;
    for (std::size_t i = 1; i < n; ++i) {
        edges.push_back({i - 1, i, i == n / 2 ? 1u : 8u});
    }
    const glp::Plan chain(nodes, edges);
    CHECK(chain.peak_states() == 3);
    glp::Workspace work(chain);
    std::vector<L> out(n);
    CHECK(chain.solve(out, work) == glp::Cost{1, 1});
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(out[i] == (i < n / 2 ? L::row : L::column));
    }

    // A wide join of pinned producers needs no variable digits.
    nodes.assign(n, A::blocked);
    nodes.back() = A::all;
    for (auto& edge : edges) {
        edge.to = n - 1;
    }
    const glp::Plan star(nodes, edges, {1, n});
    CHECK(star.solve(out, work) == glp::Cost{});
    CHECK(out.back() == L::blocked);

    // Reject an unrepresentable state count before workspace allocation.
    nodes.assign(100, A::all);
    edges.clear();
    for (std::size_t i = 0; i < 99; ++i) {
        edges.push_back({i, 99, 1});
    }
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    CHECK(::test::throws<std::length_error>([&] { glp::Plan p(nodes, edges, {limit, limit}); }));
    return 0;
}
