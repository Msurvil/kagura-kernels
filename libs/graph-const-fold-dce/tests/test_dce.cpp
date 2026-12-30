#include "check.hpp"

using namespace gcfd;

int main() {
    Graph g{{Node::i64(99), {Op::input_i64}, {Op::input_i64}, Node::i64(0),
             {Op::select, 3, 0, 1}, {Op::select, 2, 4, 1}, {Op::add, 5, 2},
             {Op::mul, 6, 4}, {Op::mul, 6, 0}, {Op::select, 3, 6, 0}},
            {7, 5, 6, 7, 1}};
    std::vector<Scratch> work(g.nodes.size());
    const auto r = gcfd::optimize(g, work);
    CHECK(r.error == Error::ok && r.removed == 6 && r.bypassed == 3 && !r.folded);
    const Graph expected{{{Op::input_i64}, {Op::input_i64}, {Op::add, 0, 1},
                          {Op::mul, 2, 0}}, {3, 0, 2, 3, 0}};
    CHECK(test::same(g, expected));
    constexpr Id mapping[]{none, 0, 1, none, 0, 0, 2, 3, none, none};
    for (std::size_t i = 0; i < work.size(); ++i) CHECK(work[i].mapped == mapping[i]);

    g.outputs.clear();
    CHECK(gcfd::optimize(g, work).removed == 4 && g.nodes.empty());
    CHECK(!test::run(g).changed());
    return 0;
}
