#include "check.hpp"

using namespace gcfd;

namespace test {
void reject(Graph g, Error expected, std::size_t index, bool short_buffer = false) {
    const Graph before = g;
    std::vector<Scratch> work(g.nodes.size() - (short_buffer ? 1 : 0));
    const auto r = gcfd::optimize(g, work);
    CHECK(r.error == expected && r.index == index && !r.changed());
    CHECK(test::same(before, g));
}
} // namespace test

int main() {
    Graph g{{Node::i64(7), {Op::mul, 0, 0}}, {1}};
    test::reject(g, Error::short_workspace, 0, true);
    g.outputs.push_back(2);
    test::reject(g, Error::bad_output, 1);
    g.outputs.pop_back();
    g.add({Op::add, 1, 2});
    test::reject(g, Error::bad_edge, 2);
    g.nodes[2] = {Op::add, 1};
    test::reject(g, Error::bad_edge, 2);
    g.nodes[2] = {Op::input_i64, 0};
    test::reject(g, Error::bad_edge, 2);
    g.nodes[2] = {static_cast<Op>(255)};
    test::reject(g, Error::bad_op, 2);
    test::reject({{{Op::rank, 1}, Node::shape({})}, {}}, Error::bad_edge, 0);
    test::reject({{Node::i64(1), Node::f64(3), {Op::mul, 0, 1}}, {}}, Error::bad_type, 2);
    test::reject({{Node::tensor({9, {}})}, {}}, Error::bad_shape, 0);
    test::reject({{Node::tensor({1, {-2}})}, {}}, Error::bad_shape, 0);
    test::reject({{Node::shape({1, {-1}})}, {}}, Error::bad_shape, 0);
    test::reject({{Node::shape({5, {}}), {Op::concat, 0, 0}}, {}}, Error::bad_shape, 1);
    test::reject({{Node::i64(1), Node::shape({}), Node::shape({1, {1}}),
                   {Op::select, 0, 1, 2}}, {}}, Error::bad_shape, 3);
    return 0;
}
