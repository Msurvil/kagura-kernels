#include "test.hpp"

int main() {
    using gg::Op;
    const gg::Graph graph{3, {{Op::mul, {0, 1}}, {Op::add, {3, 2}}}, {4}};
    const gg::Program plain(graph), fused(graph, gg::Fusion::enabled);
    // Both products round to the opposite of the bias before a separate add.
    const float inputs[]{0x1.000002p0f, 0x1.000002p0f, 0x1.fffffcp-1f,
                         0x1.000002p0f, -1, -0x1.000004p0f};
    float work[4]{};
    gg::Report reports[1]{};
    CHECK(!gg::check(plain, fused, 2, inputs, work, reports));
    CHECK(reports[0].first_failure == 0 && reports[0].max_abs == 0x1p-46);
    CHECK(reports[0].cosine == 0);
    CHECK(gg::check(plain, fused, 2, inputs, work, reports, {0xffffffffu, 0x1p-46, 0}));
    const auto out = fused.evaluate(2, inputs, work);
    CHECK(out[0][0] == -0x1p-46f && out[0][1] == 0x1p-46f);

    const gg::Program clipped({3, {{Op::mul_add_relu, {0, 1, 2}}}, {3}});
    const auto positive = clipped.evaluate(2, inputs, work);
    CHECK(positive[0][0] == 0 && positive[0][1] == 0x1p-46f);

    constexpr float largest = std::numeric_limits<float>::max();
    const float overflow[]{largest, 2, -largest};
    CHECK(fused.evaluate(1, overflow, work)[0][0] == largest);
    CHECK(!gg::check(plain, fused, 1, overflow, work, reports,
                     {0xffffffffu, std::numeric_limits<double>::infinity(), -1}));
    CHECK(reports[0].first_nonfinite == 0);
    return 0;
}
