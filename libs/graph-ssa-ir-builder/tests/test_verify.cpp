#include "check.hpp"

int main() {
    using ir::Op;
    const ir::TensorType type{ir::DType::f32, {2, 3}};
    const ir::TensorType other{ir::DType::f32, {3, 2}};
    ir::Node nodes[]{{Op::input, type}, {Op::relu, type, {0}}};
    const ir::GraphView view{nodes};
    ir::verify(view);
    const ir::Node invalid[]{
        {Op::input, type, {0}},
        {Op::relu, type},
        {Op::relu, type, {0}, {0}},
        {Op::add, type, {0}},
        {Op::mul, type, {}, {0}},
        {Op::relu, other, {0}},
        {Op::cast, other, {0}},
        {Op::reshape, {ir::DType::i8, {6}}, {0}},
        {Op::reshape, {ir::DType::f32, {7}}, {0}},
        {Op::matmul, type, {0}, {0}},
        {Op::add, other, {0}, {0}},
        {static_cast<Op>(255), type, {0}}
    };
    for (const auto& node : invalid) {
        nodes[1] = node;
        THROWS(std::invalid_argument, ir::verify(view));
        THROWS(std::invalid_argument, ir::serialize(view));
    }
    nodes[1] = {Op::mul, type, {0}, {2}};
    THROWS(std::out_of_range, ir::check_types(view));
    nodes[1] = {Op::relu, type, {9}};
    THROWS(std::out_of_range, ir::verify(view));
    nodes[1] = {Op::input, type};
    const ir::Value bad_outputs[]{{2}};
    THROWS(std::out_of_range, ir::serialize({nodes, bad_outputs}));
    return 0;
}
