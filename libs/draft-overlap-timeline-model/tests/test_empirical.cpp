#include "check.hpp"
#include "draft_overlap/model.hpp"

#include <array>
#include <limits>

int main() {
    using draft_overlap::MissDistribution;
    const draft_overlap::LayerModel model(4);
    const std::array<std::uint64_t, 5> counts{1, 3, 0, 0, 4};
    const auto histogram = MissDistribution::empirical(counts);
    test::near(histogram.probabilities()[0], 0.125);
    test::near(histogram.probabilities()[1], 0.375);
    test::near(histogram.probabilities()[4], 0.5);
    test::require(histogram.most_misses() == 4);

    const auto mixed = model.evaluate(histogram);
    test::near(mixed.gpu_us, (11.0 + 3.0 * 9.0) / 8.0);
    test::near(mixed.cpu_us, (3.0 * 6.0 + 4.0 * 16.5) / 8.0);
    test::near(mixed.overlap_us, (11.0 + 3.0 * 9.0 + 4.0 * 16.5) / 8.0);
    test::near(mixed.exposed_cpu_us, 8.25);
    test::near(mixed.exposure_probability, 0.5);
    test::require(!mixed.fully_hidden);

    constexpr auto many = std::numeric_limits<std::uint64_t>::max();
    const std::array<std::uint64_t, 5> bounded{many, many, 0, 0, 0};
    const auto hidden = model.evaluate(MissDistribution::empirical(bounded));
    test::require(hidden.fully_hidden);
    test::near(hidden.cpu_us, 3.0);
    test::near(hidden.overlap_us, 10.0);
    test::near(hidden.speedup(), 1.3);
    test::near(hidden.exposure_probability, 0.0);
}
