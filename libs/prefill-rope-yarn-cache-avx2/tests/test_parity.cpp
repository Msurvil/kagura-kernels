#include "check.hpp"

#include <algorithm>
#include <array>

int main() {
    constexpr std::array<std::size_t, 11> ids{0, 1, 70, 17, 82, 3, 33, 70, 10, 44, 9};
    const auto backend = rope::avx2_available() ? rope::Backend::avx2 : rope::Backend::automatic;
    double max_scalar = 0.0;
    double max_reference = 0.0;
    for (std::size_t d = 2; d <= 258; d += 2) {
        const auto mode = test::modes[(d / 2) % 5];
        const rope::Cache cache({d, 17389, 27, 83, mode, 32, 1, true});
        const auto n = d * ids.size() * 3;
        const auto data = test::inputs(n + 2, static_cast<std::uint32_t>(d));
        const auto src = std::span(data).subspan(1, n);
        const std::vector<double> exact_src(src.begin(), src.end());
        std::vector<double> reference(n);
        std::vector<float> scalar(n);
        for (const auto layout : test::layouts) {
            for (const bool packed : {false, true}) {
                rope::Batch batch{ids.size(), 3, layout, 5};
                if (packed) {
                    batch = {ids.size(), 3, layout, 0, ids};
                }
                rope::rotate_reference(cache, batch, exact_src, reference);
                rope::rotate(cache, batch, src, scalar, rope::Backend::scalar);
                std::vector<float> storage(n + 2, -42.0f);
                const auto result = std::span(storage).subspan(1, n);
                rope::rotate(cache, batch, src, result, backend);
                CHECK(storage.front() == -42.0f && storage.back() == -42.0f);
                auto inplace = data;
                rope::rotate_inplace(cache, batch, std::span(inplace).subspan(1, n));
                CHECK(inplace.front() == data.front() && inplace.back() == data.back());
                for (std::size_t i = 0; i < n; ++i) {
                    CHECK(result[i] == inplace[i + 1]);
                    const double err = std::abs(static_cast<double>(result[i]) - scalar[i]);
                    const double ref_err = std::abs(result[i] - reference[i]);
                    CHECK(err <= 1e-6 && ref_err <= 3e-7);
                    max_scalar = std::max(max_scalar, err);
                    max_reference = std::max(max_reference, ref_err);
                }
            }
        }
    }
    std::printf("AVX2/FMA %s, max absolute error vs scalar %.9g, vs FP64 %.9g\n",
                rope::avx2_available() ? "enabled" : "disabled", max_scalar, max_reference);
}
