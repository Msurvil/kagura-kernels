#include "test.hpp"

#include <algorithm>

int main() {
    constexpr std::size_t bins = 8;
    constexpr int draws = 1'000'000;
    const std::array target{test::row({1, 3, 2, 1, 4, 0, 2, 3}), dr::Distribution(bins)};
    const std::array draft{test::row({5, 1, 0, 2, 2, 4, 1, 1})};
    const auto p = target.front().probabilities();
    const auto q = draft.front().probabilities();
    dr::Sampler direct(bins, dr::Backend::scalar);
    dr::Sampler proposal(bins, dr::Backend::scalar);
    dr::Sampler verifier(bins);
    direct.prepare(target.front());
    proposal.prepare(draft.front());

    // Exact check on binary fractions. Multiply through by the residual
    // mass so the identity never needs a rounded division.
    const double mass = verifier.prepare_residual(target.front(), draft.front());
    double rejection = 0;
    for (std::size_t i = 0; i < bins; ++i) {
        rejection += std::max(0.0, q[i] - p[i]);
    }
    CHECK(mass == rejection && rejection == 9.0 / 16);
    for (std::size_t i = 0; i < bins; ++i) {
        const double residual = verifier.cdf()[i] - (i == 0 ? 0.0 : verifier.cdf()[i - 1]);
        CHECK(std::min(q[i], p[i]) * mass + rejection * residual == p[i] * mass);
    }

    std::mt19937_64 direct_rng(100), draft_rng(200), verify_rng(300);
    std::array<int, bins> direct_counts{}, spec_counts{};
    int rejected = 0;
    for (int i = 0; i < draws; ++i) {
        ++direct_counts[direct.draw(dr::uniform01(direct_rng))];
        const std::array token{proposal.draw(dr::uniform01(draft_rng))};
        const auto result = verifier.verify(token, draft, target, verify_rng);
        rejected += result.accepted == 0;
        ++spec_counts[result.accepted ? token[0] : result.bonus];
    }

    double distance = 0, direct_error = 0, spec_error = 0, chi_squared = 0;
    for (std::size_t i = 0; i < bins; ++i) {
        const double d = direct_counts[i];
        const double s = spec_counts[i];
        distance += std::abs(d - s) / (2 * draws);
        direct_error += std::abs(d / draws - p[i]) / 2;
        spec_error += std::abs(s / draws - p[i]) / 2;
        if (p[i] == 0) {
            CHECK(s == 0 && d == 0);
        } else {
            CHECK(s + d > 0);
            chi_squared += (s - d) * (s - d) / (s + d);
        }
    }
    std::printf("%d draws per method, TVD %.7f, direct vs p %.7f, speculative vs p %.7f, "
                "two-sample chi-squared %.5f (6 df), rejection %.6f\n",
                draws, distance, direct_error, spec_error, chi_squared,
                static_cast<double>(rejected) / draws);
    CHECK(distance < 0.005 && direct_error < 0.005 && spec_error < 0.005);
    CHECK(chi_squared < 30.0);
    CHECK(std::abs(static_cast<double>(rejected) / draws - rejection) < 0.003);
}
