#include "check.hpp"
#include "ocs/channels.hpp"

#include <algorithm>
#include <array>

int main() {
    constexpr std::array samples{1.f, -7.f, 1.f, 1.f, -1.f, 7.f, -1.f, -1.f};
    const ocs::MatrixView matrix{samples, 2, 4};
    const auto scores = ocs::score_channels(matrix);
    CHECK(test::near(scores[1].z_score, std::sqrt(3.0)));
    CHECK(test::near(scores[1].max_to_median, 7.0));
    CHECK(test::near(scores[1].weighted_variance, 49.0));
    CHECK(test::near(scores[1].score, std::sqrt(3.0) + 6 + std::sqrt(49.0 / 13) - 1));
    CHECK(scores[0].score == 0);

    const auto top = ocs::detect_channels(matrix, {.top_pct = 25.01});
    CHECK(std::ranges::equal(top.outlier_indices(), std::array{0u, 1u}));
    CHECK(std::ranges::equal(top.bulk_indices(), std::array{2u, 3u}));
    const auto threshold = ocs::select_channels(scores, {
        .selection = ocs::Selection::threshold, .tau = scores[1].score});
    CHECK(std::ranges::equal(threshold.outlier_indices(), std::array{1u}));
    CHECK(ocs::select_channels(scores, {.top_pct = 0}).outlier_indices().empty());
    CHECK(ocs::select_channels(scores, {.top_pct = 100}).bulk_indices().empty());

    // The same weights acquire different importance when only column 3 is active.
    constexpr std::array tied{2.f, 2.f, 2.f, 2.f, -2.f, -2.f, -2.f, -2.f};
    constexpr std::array activations{0.f, 0.f, 0.f, 3.f,
                                     0.f, 0.f, 0.f, 0.f,
                                     0.f, 0.f, 0.f, -6.f};
    const ocs::MatrixView weights{tied, 2, 4}, calibration{activations, 3, 4};
    const auto calibrated = ocs::score_channels(weights, calibration);
    CHECK(calibrated[3].weighted_variance == 60.0);
    CHECK(calibrated[3].score == 1.0);
    CHECK(ocs::detect_channels(weights).outlier_indices()[0] == 0);
    CHECK(ocs::detect_channels(weights, {}, calibration).outlier_indices()[0] == 3);
    CHECK(ocs::detect_channels(calibration).outlier_indices()[0] == 3);

    constexpr std::array zeros{0.f, 0.f, 0.f};
    for (const auto& s : ocs::score_channels({zeros, 1, 3})) {
        CHECK(s.z_score == 0 && s.max_to_median == 1 && s.score == 0);
    }
    constexpr std::array sparse{0.f, 0.f, -8.f};
    const auto sp = ocs::score_channels({sparse, 1, 3});
    CHECK(test::near(sp[2].max_to_median, 3.0));
    constexpr std::array even{0.f, 2.f, 4.f, 9.f};
    CHECK(ocs::score_channels({even, 1, 4})[3].max_to_median == 3.0);
}
