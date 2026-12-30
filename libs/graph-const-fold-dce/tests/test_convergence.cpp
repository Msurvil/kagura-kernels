#include "check.hpp"

using namespace gcfd;

int main() {
    Graph g{{{Op::input_i64}, Node::i64(1)}, {}};
    Id constant = 1;
    Id runtime = 0;
    constexpr std::size_t depth = 40000;
    g.nodes.reserve(depth * 3 + 2);
    for (std::size_t i = 0; i < depth; ++i) {
        constant = g.add({Op::add, constant, 1});
        runtime = g.add({Op::add, runtime, 1});
        runtime = g.add({Op::select, constant, runtime, 0});
    }
    g.outputs = {constant, runtime};
    std::vector<Scratch> work(g.nodes.size());
    const auto first = gcfd::optimize(g, work);
    CHECK(first.error == Error::ok && first.bypassed == depth && first.folded == depth);
    CHECK(g.nodes.size() == depth + 3 && test::output(g).integer == 40001);
    CHECK(test::output(g, 1).op == Op::add);
    const Graph stable = g;
    const auto second = gcfd::optimize(g, work);
    CHECK(second.error == Error::ok && !second.changed() && test::same(stable, g));
    for (Id i = 0; i < g.nodes.size(); ++i) CHECK(work[i].mapped == i);
    return 0;
}
