#include "check.hpp"
#include "draft_overlap/distribution.hpp"

#include <array>
#include <cmath>

int main() {
    using draft_overlap::MissDistribution;
    constexpr auto limit = draft_overlap::max_active;
    for (double h : {0.0, 1e-12, 0.05, 0.33, 0.5, 0.89, std::nextafter(1.0, 0.0), 1.0}) {
        // Independent Bernoulli convolution for each successive expert.
        std::array<double, limit + 1> reference{1.0};
        for (std::size_t k = 0; k <= limit; ++k) {
            if (k != 0) {
                for (std::size_t m = k; m > 0; --m) {
                    reference[m] = h * reference[m] + (1.0 - h) * reference[m - 1];
                }
                reference[0] *= h;
            }
            const auto dist = MissDistribution::binomial(k, h);
            const auto p = dist.probabilities();
            test::require(dist.active() == k && p.size() == k + 1);
            test::require(dist.most_misses() == (h == 1.0 ? 0 : k));
            double sum = 0.0;
            double mean = 0.0;
            for (std::size_t m = 0; m <= k; ++m) {
                test::require(p[m] >= 0.0 && p[m] <= 1.0);
                test::near(p[m], reference[m], 2e-14 * reference[m] + 1e-320);
                sum += p[m];
                mean += static_cast<double>(m) * p[m];
            }
            test::near(sum, 1.0, 2e-15);
            test::near(mean, static_cast<double>(k) * (1.0 - h), 1e-13);
        }
    }
}
