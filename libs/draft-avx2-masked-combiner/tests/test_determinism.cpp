#include "test_common.hpp"

#include <array>
#include <cstring>

int main() {
    constexpr std::size_t k_count = 8;
    constexpr std::size_t dimension = 129;
    std::array<float, dimension> base{};
    std::array<std::array<float, dimension>, k_count> storage{};
    std::array<const float*, k_count> rows{};
    std::array<masked_combiner::slot_id_t, k_count> slots{0, -1, 2, 3, -1, 5, 6, -1};
    std::array<float, k_count> weights{};
    std::array<float, dimension> first{};
    std::array<float, dimension> second{};
    for (std::size_t d = 0; d < dimension; ++d) {
        base[d] = test_support::pattern(d, 101);
        for (std::size_t k = 0; k < k_count; ++k) storage[k][d] = test_support::pattern(d, k + 107);
    }
    for (std::size_t k = 0; k < k_count; ++k) {
        rows[k] = (slots[k] >= 0) ? storage[k].data() : nullptr;
        weights[k] = static_cast<float>(k + 1) * 0.015625f;
    }
    masked_combiner::combine_fp32(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                                  dimension, first.data());
    masked_combiner::combine_fp32(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                                  dimension, second.data());
    test_support::require(std::memcmp(first.data(), second.data(), sizeof(first)) == 0,
                          "repeated calls must be bit deterministic");
    return 0;
}
