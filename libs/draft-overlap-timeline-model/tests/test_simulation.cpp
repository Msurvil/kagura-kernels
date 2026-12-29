#include "check.hpp"
#include "draft_overlap/model.hpp"

#include <algorithm>
#include <random>

int main() {
    using draft_overlap::MissDistribution;
    constexpr std::uint64_t seed = 20261229;
    const auto a = MissDistribution::simulate(4, 0.5, 256, seed);
    const auto b = MissDistribution::simulate(4, 0.5, 256, seed);
    test::require(std::ranges::equal(a.probabilities(), b.probabilities()));

    // At h=1/2 the leading bit specifies a miss. Verify the order of draws.
    std::mt19937_64 reference(seed);
    std::array<unsigned, 5> observed{};
    for (unsigned i = 0; i < 256; ++i) {
        unsigned misses = 0;
        for (unsigned j = 0; j < 4; ++j) {
            misses += static_cast<unsigned>(reference() >> 63);
        }
        ++observed[misses];
    }
    for (std::size_t i = 0; i < observed.size(); ++i) {
        test::near(a.probabilities()[i], observed[i] / 256.0, 0.0);
    }

    double worst = 0.0;
    for (std::size_t k = 2; k <= 8; ++k) {
        const draft_overlap::LayerModel model(k);
        for (unsigned step = 0; step <= 10; ++step) {
            const double h = step / 10.0;
            const auto trace = MissDistribution::simulate(k, h, 100'000, seed + (k - 2) * 101 + step * 10);
            const auto exact = model.binomial(h);
            const auto sampled = model.evaluate(trace);
            const double diff = std::abs(sampled.overlap_us / exact.overlap_us - 1.0);
            test::require(diff < 0.01);
            worst = std::max(worst, diff);
            if (step == 0 || step == 10) {
                test::near(diff, 0.0, 0.0);
                test::near(sampled.speedup(), 1.0);
            }
        }
    }
    std::cout << "Worst relative makespan error over 77 traces: " << 100.0 * worst << "%\n";
}
