#include "check.hpp"

namespace test {
constexpr bool fold_arrays() {
    using namespace gcfd;
    Node nodes[]{Node::tensor({3, {2, 3, 4}}), {Op::shape_of, 0}, {Op::numel, 1},
                 Node::i64(2), {Op::mul, 2, 3}, {Op::select, 2, 4, 3},
                 Node::f64(-0.0), Node::f64(3.5), {Op::div, 6, 7}, {Op::input_tensor}};
    Id outputs[]{8, 5};
    Scratch work[10]{};
    GraphView view{nodes, outputs};
    const auto r = gcfd::optimize(view, work);
    if (r.error != Error::ok || r.folded != 4 || r.bypassed != 1 || r.removed != 8)
        return false;
    if (work[5].mapped != 0 || work[9].mapped != none || view.nodes.size() != 2)
        return false;
    if (outputs[0] != 1 || outputs[1] != 0 || nodes[0].integer != 48 ||
        std::bit_cast<std::uint64_t>(nodes[1].real) != std::bit_cast<std::uint64_t>(-0.0))
        return false;
    const auto stable = gcfd::optimize(view, work);
    return stable.error == Error::ok && !stable.changed();
}
} // namespace test

static_assert(test::fold_arrays());

int main() {
    CHECK(test::fold_arrays());
    return 0;
}
