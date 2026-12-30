#include "check.hpp"

int main() {
    using ir::DType;
    using ir::Op;
    CHECK(ir::serialize({}) == "graph-ssa 1\nreturn()\n");
    ir::Graph g;
    const auto a = g.input({DType::f32, {2, 3}});
    const auto b = g.input({DType::f32, {3, 2}});
    const auto bias = g.input({DType::f32});
    const auto product = g.matmul(a, b);
    const auto shifted = g.add(product, bias);
    const auto clipped = g.relu(shifted);
    const auto flat = g.reshape(clipped, {4});
    const auto result = g.cast(g.mul(flat, flat), DType::i8);
    g.output(result);
    g.output(product);
    g.output(result);
    const std::string expected =
        "graph-ssa 1\n"
        "%0 = input() : f32[2,3]\n"
        "%1 = input() : f32[3,2]\n"
        "%2 = input() : f32[]\n"
        "%3 = matmul(%0,%1) : f32[2,2]\n"
        "%4 = add(%3,%2) : f32[2,2]\n"
        "%5 = relu(%4) : f32[2,2]\n"
        "%6 = reshape(%5) : f32[4]\n"
        "%7 = mul(%6,%6) : f32[4]\n"
        "%8 = cast(%7) : i8[4]\n"
        "return(%8,%3,%8)\n";
    CHECK(ir::serialize(g.view()) == expected);

    const ir::TensorType t{DType::f64};
    const ir::Node ordered[]{{Op::input,t}, {Op::input,t}, {Op::relu,t,{1}}, {Op::add,t,{0},{2}}};
    ir::Node shuffled[]{{Op::add,t,{1},{3}}, {Op::input,t}, {Op::input,t}, {Op::relu,t,{2}}};
    const ir::Value last[]{{3}}, first[]{{0}};
    const auto original = ir::serialize({ordered, last});
    CHECK(ir::serialize({shuffled, first}) == original);
    shuffled[0] = {Op::add, t, {3}, {1}};
    CHECK(ir::serialize({shuffled, first}) != original);
    return 0;
}
