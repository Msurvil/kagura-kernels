#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <cmath>

using namespace draft_sparse_gumbel_top64;

int main() {
    require_test(splitmix64(0) == 0xe220a8397b1dcdafULL, "SplitMix64 reference vector");
    require_test(splitmix64_at(77, 19) == splitmix64_at(77, 19), "counter determinism");
    for (std::uint64_t i = 0; i < 1000; ++i) {
        const double u = uniform01(11, i);
        require_test(u > 0.0 && u < 1.0, "uniform endpoint exclusion");
        require_test(std::isfinite(gumbel_noise(11, i)), "finite Gumbel noise");
    }
    return 0;
}
