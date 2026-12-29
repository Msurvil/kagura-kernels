#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cmath>

using namespace draft_sparse_gumbel_top64;

int main() {
    std::array<float, 257> probabilities{};
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        probabilities[i] = static_cast<float>(i + 1U) / 33153.0F;
    }
    const auto scalar = sample_gumbel_top_k_scalar(probabilities, 0x12345678ULL, 64);
    const auto fast = sample_gumbel_top_k(probabilities, 0x12345678ULL, 64);
    require_test(scalar.count == 64 && fast.count == 64, "Top-64 count");
    for (std::size_t i = 0; i < scalar.count; ++i) {
        require_test(scalar.vocab_ids[i] == fast.vocab_ids[i], "scalar and fast ID parity");
        require_test(std::bit_cast<std::uint32_t>(scalar.gumbel_scores[i]) ==
                         std::bit_cast<std::uint32_t>(fast.gumbel_scores[i]),
                     "scalar and fast score parity");
        if (i != 0U) {
            require_test(scalar.gumbel_scores[i - 1U] >= scalar.gumbel_scores[i],
                         "Top-K score ordering");
        }
        for (std::size_t j = 0; j < i; ++j) {
            require_test(scalar.vocab_ids[i] != scalar.vocab_ids[j], "Top-K uniqueness");
        }
    }
    require_test(sample_gumbel_top_k(probabilities, 1, 0).count == 0, "zero K");
    return 0;
}
