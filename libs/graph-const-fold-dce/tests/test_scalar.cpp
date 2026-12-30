#include "check.hpp"

#include <cmath>

using namespace gcfd;

int main() {
    Graph g{{Node::i64(17), Node::i64(-3), {Op::div, 0, 1}, {Op::mul, 2, 1},
             {Op::sub, 0, 3}, {Op::add, 3, 4}, {Op::input_i64}, {Op::mul, 6, 5}},
            {2, 4, 5, 7}};
    const auto r = test::run(g);
    CHECK(r.folded == 4 && r.removed == 3);
    CHECK(test::output(g).integer == -5 && test::output(g, 1).integer == 2);
    CHECK(test::output(g, 2).integer == 17);
    CHECK(test::output(g, 3).op == Op::mul);
    CHECK(test::output(g, 3).inputs[1] == g.outputs[2]);

    Graph f{{Node::f64(1.25), Node::f64(0.5), {Op::add, 0, 1}, {Op::sub, 2, 1},
             {Op::div, 3, 1}, Node::f64(-0.0), {Op::mul, 4, 5}, {Op::div, 0, 5}},
            {4, 6, 7}};
    CHECK(test::run(f).folded == 4);
    CHECK(test::output(f).real == 2.5);
    CHECK(test::output(f, 1).real == 0 && std::signbit(test::output(f, 1).real));
    CHECK(test::output(f, 2).op == Op::div);
    return 0;
}
