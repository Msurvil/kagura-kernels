#include "test.hpp"

int main() {
    using gg::Op;
    const gg::Program reference({2, {{Op::add, {0, 1}}, {Op::relu, {2}}}, {3, 1, 2}});
    const gg::Program candidate({2, {{Op::add_relu, {1, 0}}, {Op::add, {1, 0}}}, {2, 1, 3}});
    const gg::Program broken({2, {{Op::sub, {0, 1}}, {Op::relu, {2}}}, {3, 1, 2}});
    const float inputs[]{1, 3, -2, 0, 1, -1};
    std::vector<float> work(gg::workspace_size(reference, candidate, 3));
    CHECK(work.size() == 12);
    gg::Report reports[3]{};
    CHECK(!gg::check(reference, broken, 3, inputs, work, reports));
    CHECK(!reports[0].passed && reports[0].first_failure == 1);
    CHECK(reports[1].passed && !reports[2].passed && reports[2].max_abs == 2);
    CHECK(gg::check(reference, candidate, 3, inputs, work, reports));
    for (const auto& report : reports) {
        CHECK(report.passed && report.first_failure == gg::npos);
        CHECK(report.cosine == 1 && report.max_abs == 0 && report.max_ulps == 0);
    }
    const gg::Program identity({2, {}, {0, 1, 1}});
    CHECK(gg::check(identity, identity, 3, inputs, {}, reports));
    const gg::Program invalid({0, {gg::Node::constant(std::numeric_limits<float>::quiet_NaN()),
                                  {Op::relu, {0}}}, {1}});
    CHECK(!gg::check(invalid, invalid, 1, {}, work, std::span{reports}.first(1)));
    CHECK(reports[0].first_nonfinite == 0);
    return 0;
}
