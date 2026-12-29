#include "check.hpp"

#include <array>

int main() {
    constexpr std::size_t ctx = 131072 + 129;
    constexpr std::size_t dim = 128;
    constexpr std::size_t heads = 2;
    constexpr std::array<std::size_t, 8> ids{ctx - 1, 0, 131072, 131071, 65536, 1, 131071, 4096};
    const rope::Cache cache({dim, 10000, 4096, ctx, rope::Scaling::yarn});
    CHECK(cache.table_bytes() == ctx * dim * sizeof(float));
    // At this distance even rounding the frequency to FP32 before multiplying
    // by the position would introduce a substantial phase error.
    const auto last = cache.row(ctx - 1);
    const double phase = static_cast<double>(ctx - 1) * std::pow(10000.0, -2.0 / dim);
    NEAR(last.cos[1], std::cos(phase), 4e-8);
    NEAR(last.sin[1], std::sin(phase), 4e-8);

    const auto src = test::inputs(ids.size() * dim * heads);
    const std::vector<double> reference_src(src.begin(), src.end());
    std::vector<double> reference(src.size());
    std::vector<float> scalar(src.size()), out(src.size());
    for (auto layout : test::layouts) {
        for (const auto batch : {rope::Batch{ids.size(), heads, layout, 0, ids},
                                 rope::Batch{ids.size(), heads, layout, ctx - ids.size()}}) {
            rope::rotate_reference(cache, batch, reference_src, reference);
            rope::rotate(cache, batch, src, scalar, rope::Backend::scalar);
            rope::rotate(cache, batch, src, out);
            for (std::size_t i = 0; i < out.size(); ++i) {
                NEAR(out[i], scalar[i], 1e-6);
                NEAR(out[i], reference[i], 3e-7);
            }
        }
    }
}
