#include "test_common.hpp"

#include <array>

int main() {
    constexpr std::size_t dimension = 10;
    std::array<float, dimension> base{};
    std::array<std::uint16_t, dimension> row{};
    std::array<std::uint16_t, dimension> result{};
    std::array<std::uint16_t, dimension> reference{};
    const std::array<masked_combiner::slot_id_t, 1> slots{3};
    const std::array<float, 1> weights{1.0f};
    const std::array<const std::uint16_t*, 1> rows{row.data()};
    for (std::size_t d = 0; d < dimension; ++d) {
        base[d] = test_support::pattern(d, 131);
        row[d] = masked_combiner::float_to_bf16_rne(test_support::pattern(d, 137));
    }
    masked_combiner::combine_bf16_to_bf16(base.data(), slots.data(), weights.data(), rows.data(),
                                           1, dimension, result.data());
    masked_combiner::combine_bf16_to_bf16_scalar(base.data(), slots.data(), weights.data(),
                                                 rows.data(), 1, dimension, reference.data());
    for (std::size_t d = 0; d < dimension; ++d) {
        test_support::require(result[d] == reference[d], "BF16-to-BF16 API mismatch");
    }
    return 0;
}
