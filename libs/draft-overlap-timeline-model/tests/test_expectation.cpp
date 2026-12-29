#include "check.hpp"
#include "draft_overlap/model.hpp"

#include <algorithm>
#include <bit>

int main() {
    for (unsigned k = 1; k <= 8; ++k) {
        const draft_overlap::LayerModel model(k);
        for (unsigned step = 0; step <= 100; ++step) {
            const double h = static_cast<double>(step) / 100.0;
            // Enumerate the 2^K individual routing patterns, including ties.
            double serial = 0.0;
            double overlap = 0.0;
            double exposure = 0.0;
            for (unsigned pattern = 0; pattern < (1u << k); ++pattern) {
                const auto hits = static_cast<unsigned>(std::popcount(pattern));
                const unsigned misses = k - hits;
                const double cpu = misses ? 2.5 + 3.5 * misses : 0.0;
                const double gpu = hits ? 3.0 + 2.0 * hits : 0.0;
                double p = 1.0;
                for (unsigned i = 0; i < k; ++i) {
                    p *= (pattern & (1u << i)) ? h : 1.0 - h;
                }
                serial += p * (cpu + gpu);
                overlap += p * std::max(cpu, gpu);
                exposure += cpu > gpu ? p : 0.0;
            }
            const auto mean = model.binomial(h);
            test::near(mean.serial_us, serial);
            test::near(mean.overlap_us, overlap);
            test::near(mean.exposed_cpu_us, overlap - mean.gpu_us);
            test::near(mean.exposure_probability, exposure);
            test::near(mean.speedup(), serial / overlap);
            test::require(mean.speedup() >= 1.0 - 1e-14 && mean.speedup() <= 2.0);
            test::require(mean.fully_hidden == (step == 100));
        }
    }
    // With one expert, neither route can overlap the other.
    const auto exclusive = draft_overlap::LayerModel(1).binomial(0.5);
    test::near(exclusive.overlap_us, 5.5);
    test::near(exclusive.speedup(), 1.0);
    test::require(exclusive.overlap_us > std::max(exclusive.gpu_us, exclusive.cpu_us));
}
