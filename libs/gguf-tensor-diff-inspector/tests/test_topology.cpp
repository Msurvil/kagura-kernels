#include "support.hpp"

int main() {
    using S = ggdiff::Status;
    const auto a = fx::gguf({
        {"same", 0, {2, 3}, fx::repeated(2, 6)},
        {"reshape", 30, {2, 3}, fx::repeated(1, 6, true)},
        {"before", 0, {1}, fx::floats({1})},
        {"dtype", 1, {2}, {0, 60, 0, 60}}
    });
    const auto b = fx::safe({
        {"after", "I8", {1}, {1}},
        {"dtype", "F32", {2}, fx::floats({1, 1})},
        {"reshape", "F32", {3, 2}, fx::repeated(1, 6)},
        {"same", "F32", {2, 3}, fx::repeated(2, 6)}
    });
    const auto r = fx::diff(a, b);
    CHECK(r.passed() && r.tensors.size() == 5 && r.top.empty());
    for (auto c : r.counts) CHECK(c == 1);
    CHECK(r.tensors[0].status == S::OnlyInB && !r.tensors[0].a);
    CHECK(r.tensors[1].status == S::OnlyInA && !r.tensors[1].b);
    CHECK(r.tensors[2].status == S::DtypeChanged && r.tensors[2].metrics->rmse == 0);
    CHECK(r.tensors[3].status == S::ShapeMismatch && !r.tensors[3].metrics);
    CHECK(r.tensors[4].status == S::Matched && r.tensors[4].metrics->samples == 6);
    ggdiff::Options opts;
    opts.thresholds.strict_topology = true;
    const auto swapped = fx::diff(b, a, opts);
    CHECK(swapped.failures == 4 && swapped.tensors[0].status == S::OnlyInA);
    opts.thresholds.strict_topology = false;
    opts.thresholds.max_abs_err = 0.;
    CHECK(fx::diff(a, b, opts).failures == 3);
    CHECK(fx::diff(a, a, opts).passed());
    CHECK(fx::diff(b, b, opts).passed());
    CHECK(fx::diff(fx::gguf({}), fx::safe({})).tensors.empty());
}
