#include "check.hpp"

#include <random>
#include <vector>

namespace test {

bool accepts(A mask, L value) {
    return (static_cast<unsigned>(mask) & (1u << static_cast<unsigned>(value))) != 0;
}

// Enumerate every legal assignment independently of the frontier order.
struct Oracle {
    std::span<const A> nodes;
    std::span<const glp::Edge> edges;
    std::vector<L> candidate;
    glp::Cost fewest{};
    glp::Cost lightest{};
    bool initialized = false;

    void visit(std::size_t i) {
        if (i != nodes.size()) {
            for (L value : {L::row, L::column, L::blocked}) {
                if (::test::accepts(nodes[i], value)) {
                    candidate[i] = value;
                    this->visit(i + 1);
                }
            }
            return;
        }
        const auto cost = ::test::score(candidate, edges);
        if (!initialized || cost.transposes < fewest.transposes ||
            (cost.transposes == fewest.transposes && cost.bytes < fewest.bytes)) {
            fewest = cost;
        }
        if (!initialized || cost.bytes < lightest.bytes ||
            (cost.bytes == lightest.bytes && cost.transposes < lightest.transposes)) {
            lightest = cost;
        }
        initialized = true;
    }
};

} // namespace test

int main() {
    std::mt19937 rng(42719);
    for (int trial = 0; trial < 1000; ++trial) {
        const std::size_t n = 1 + rng() % 9;
        std::vector<A> nodes(n);
        for (auto& node : nodes) {
            node = rng() % 3 == 0 ? A::all : static_cast<A>(1 + rng() % 7);
        }
        std::vector<glp::Edge> edges;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                if (rng() % 3 == 0) {
                    edges.push_back({i, j, rng() % 23});
                }
            }
        }

        ::test::Oracle oracle{nodes, edges, std::vector<L>(n)};
        oracle.visit(0);
        const glp::Plan plan(nodes, edges);
        glp::Workspace scratch(plan);
        std::vector<L> out(n);
        for (O objective : {O::transposes, O::bytes}) {
            const auto result = plan.solve(out, scratch, objective);
            CHECK(result == (objective == O::bytes ? oracle.lightest : oracle.fewest));
            CHECK(result == ::test::score(out, edges));
            for (std::size_t i = 0; i < n; ++i) {
                CHECK(::test::accepts(nodes[i], out[i]));
            }
        }
    }
    return 0;
}
