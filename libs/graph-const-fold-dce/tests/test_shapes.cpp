#include "check.hpp"

using namespace gcfd;

int main() {
    Graph g{{Node::tensor({2, {3, 4}}), {Op::shape_of, 0}, Node::i64(2),
             {Op::singleton, 2}, {Op::concat, 3, 1}, {Op::rank, 4},
             {Op::numel, 4}, Node::i64(-2), {Op::dim, 4, 7}}, {4, 5, 6, 8}};
    CHECK(test::run(g).folded == 6 && g.nodes.size() == 4);
    const auto& shape = test::output(g);
    CHECK(shape.op == Op::const_shape && shape.extents.rank == 3);
    CHECK(shape.extents.dims == Shape{3, {2, 3, 4}}.dims);
    CHECK(test::output(g, 1).integer == 3);
    CHECK(test::output(g, 2).integer == 24);
    CHECK(test::output(g, 3).integer == 3);

    Graph partial{{Node::tensor({2, {dynamic_dim, 9}}), {Op::shape_of, 0},
                   Node::i64(0), Node::i64(1), {Op::dim, 1, 2}, {Op::dim, 1, 3},
                   {Op::rank, 1}, {Op::numel, 1}, {Op::singleton, 2}, {Op::concat, 1, 8},
                   {Op::numel, 9}}, {4, 5, 6, 7, 10}};
    CHECK(test::run(partial).folded == 4);
    CHECK(test::output(partial).op == Op::dim && test::output(partial, 1).integer == 9);
    CHECK(test::output(partial, 2).integer == 2 && test::output(partial, 3).op == Op::numel);
    CHECK(test::output(partial, 4).op == Op::const_i64 && test::output(partial, 4).integer == 0);

    Graph branch{{{Op::input_i64}, Node::tensor({2, {5, 2}}), Node::tensor({2, {5, 7}}),
                  {Op::select, 0, 1, 2}, {Op::shape_of, 3}, Node::i64(0),
                  {Op::dim, 4, 5}}, {6}};
    CHECK(test::run(branch).removed == 6 && test::output(branch).integer == 5);

    Graph equal{{{Op::input_i64}, Node::shape({1, {2}}), Node::shape({1, {2}}),
                 {Op::select, 0, 1, 2}}, {3}};
    CHECK(test::run(equal).removed == 3 && test::output(equal).op == Op::const_shape);
    CHECK(test::output(equal).extents.dims[0] == 2);

    Graph dynamic{{{Op::input_i64}, {Op::singleton, 0}, {Op::rank, 1},
                   {Op::dim, 1, 0}}, {2, 3}};
    CHECK(test::run(dynamic).folded == 1 && test::output(dynamic).integer == 1);
    CHECK(test::output(dynamic, 1).op == Op::dim);
    return 0;
}
