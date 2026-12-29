#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <array>
#include <cmath>
#include <cstdint>

using namespace draft_sparse_gumbel_top64;

int main() {
    constexpr std::array<float, 4> probabilities{0.05F, 0.15F, 0.30F, 0.50F};
    std::array<std::uint32_t, probabilities.size()> counts{};
    constexpr std::uint64_t draws = 200000;
    for (std::uint64_t draw = 0; draw < draws; ++draw) {
        const auto id = sample_gumbel_max(probabilities, 0x9f6abc1234567890ULL + draw);
        require_test(id < probabilities.size(), "sampled ID in range");
        ++counts[id];
    }
    double tvd = 0.0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        tvd += std::abs(static_cast<double>(counts[i]) / static_cast<double>(draws) - probabilities[i]);
    }
    tvd *= 0.5;
    require_test(tvd < 0.005, "Gumbel-Max TVD");
    return 0;
}
