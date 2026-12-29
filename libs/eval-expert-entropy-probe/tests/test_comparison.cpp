#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <array>
#include <limits>

int main() {
    using entropy_probe::Phase;
    using Bins = std::array<entropy_probe::Count, 3>;
    entropy_probe::Probe before(3, 3, true);
    entropy_probe::Probe after(3, 3, true);
    CHECK(!entropy_probe::compare(before, after, 0));
    CHECK(before.add_histogram(0, Bins{3, 1, 0}, Phase::prefill));
    CHECK(!entropy_probe::compare(before, after, 0));
    CHECK(after.add_histogram(0, Bins{5, 5, 0}, Phase::prefill));
    const auto forward = entropy_probe::compare(before, after, 0).value();
    const auto reverse = entropy_probe::compare(after, before, 0).value();
    CHECK(test::close(forward.kl_divergence, 0.75 * std::log(1.5) + 0.25 * std::log(0.5)));
    CHECK(test::close(reverse.kl_divergence, 0.5 * std::log(4.0 / 3.0)));
    CHECK(forward.total_variation == 0.25 && reverse.total_variation == 0.25);
    CHECK(before.record(0, 2, Phase::decode));
    CHECK(after.record(0, 0, Phase::decode));
    const auto disjoint = entropy_probe::compare(before, after, 0, Phase::decode).value();
    CHECK(std::isinf(disjoint.kl_divergence) && disjoint.kl_divergence > 0);
    CHECK(disjoint.total_variation == 1.0);
    CHECK(entropy_probe::compare(before, after, 0, Phase::prefill)->total_variation == 0.25);
    CHECK(std::isinf(entropy_probe::compare(before, after, 0)->kl_divergence));
    CHECK(test::close(entropy_probe::compare(before, after, 0)->total_variation, 14.0 / 55.0));

    CHECK(before.record(1, 1, Phase::prefill));
    CHECK(after.add_histogram(1, Bins{4, 1, 0}, Phase::prefill));
    const auto expanded = entropy_probe::compare(before, after, 1).value();
    CHECK(test::close(expanded.kl_divergence, std::log(5.0)));
    CHECK(test::close(expanded.total_variation, 0.8));
    CHECK(before.add_histogram(2, Bins{3, 5, 1}, Phase::decode));
    CHECK(after.add_histogram(2, Bins{21, 35, 7}, Phase::decode));
    const auto same = entropy_probe::compare(before, after, 2).value();
    CHECK(same.kl_divergence == 0.0 && same.total_variation == 0.0);

    // Move a single assignment between two bins above 2^53.
    constexpr auto limit = std::numeric_limits<entropy_probe::Count>::max();
    constexpr auto half = limit / 2;
    before.clear();
    after.clear();
    CHECK(before.add_histogram(0, Bins{half, half + 1, 0}, Phase::prefill));
    CHECK(after.add_histogram(0, Bins{half + 1, half, 0}, Phase::prefill));
    const auto swapped = entropy_probe::compare(before, after, 0).value();
    const double step = 1.0 / static_cast<double>(limit);
    CHECK(test::close(swapped.total_variation / step, 1.0));
    CHECK(test::close(swapped.kl_divergence / (step * step), 2.0));
    CHECK(before.record(1, 0, Phase::decode));
    CHECK(after.add_histogram(1, Bins{limit - 1, 1, 0}, Phase::decode));
    const auto tiny = entropy_probe::compare(before, after, 1).value();
    CHECK(test::close(tiny.total_variation / step, 1.0));
    CHECK(test::close(tiny.kl_divergence / step, 1.0));
}
