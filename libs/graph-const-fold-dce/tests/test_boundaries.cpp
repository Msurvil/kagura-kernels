#include "check.hpp"

using namespace gcfd;

namespace test {
void blocked(Op op, std::int64_t a, std::int64_t b) {
    Graph g{{Node::i64(a), Node::i64(b), {op, 0, 1}}, {2}};
    CHECK(!test::run(g).changed() && test::output(g).op == op);
}
} // namespace test

int main() {
    constexpr auto hi = (std::numeric_limits<std::int64_t>::max)();
    constexpr auto lo = (std::numeric_limits<std::int64_t>::min)();
    test::blocked(Op::add, hi, 1);
    test::blocked(Op::add, -1, lo);
    test::blocked(Op::sub, lo, 1);
    test::blocked(Op::sub, 0, lo);
    test::blocked(Op::div, lo, -1);
    test::blocked(Op::div, 0, 0);
    test::blocked(Op::mul, hi, 2);
    test::blocked(Op::mul, 2, lo);
    test::blocked(Op::mul, lo, 2);
    test::blocked(Op::mul, lo, -1);
    test::blocked(Op::mul, -1, lo);
    Graph signed_ok{{Node::i64(lo / 2), Node::i64(2), {Op::mul, 0, 1},
                     Node::i64(-1), {Op::sub, 3, 2}}, {2, 4}};
    CHECK(test::run(signed_ok).folded == 2);
    CHECK(test::output(signed_ok).integer == lo && test::output(signed_ok, 1).integer == hi);

    using F = std::numeric_limits<double>;
    Graph fp{{Node::f64((F::max)()), Node::f64(F::infinity()), Node::f64(F::quiet_NaN()),
              {Op::add, 0, 0}, {Op::div, 0, 1}, {Op::mul, 0, 2}}, {3, 4, 5}};
    CHECK(!test::run(fp).changed());

    Graph s{{Node::shape({}), {Op::numel, 0}, Node::shape({2, {hi, hi}}), {Op::numel, 2},
             Node::shape({max_rank, {hi, hi, 0, 1, 2, 3, 4, 5}}), {Op::numel, 4},
             Node::i64(lo), Node::i64(8), {Op::dim, 4, 6}, {Op::dim, 4, 7},
             Node::i64(-8), {Op::dim, 4, 10}, {Op::singleton, 6}}, {1, 3, 5, 8, 9, 11, 12}};
    CHECK(test::run(s).folded == 3);
    CHECK(test::output(s).integer == 1 && test::output(s, 1).op == Op::numel);
    CHECK(test::output(s, 2).op == Op::const_i64 && test::output(s, 2).integer == 0);
    CHECK(test::output(s, 3).op == Op::dim && test::output(s, 4).op == Op::dim);
    CHECK(test::output(s, 5).integer == hi && test::output(s, 6).op == Op::singleton);
    return 0;
}
