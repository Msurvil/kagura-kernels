#include "test_common.hpp"

#include <array>
#include <algorithm>

using masked_combiner::combine_fp32;
using masked_combiner::combine_fp32_scalar;
using masked_combiner::slot_id_t;

int main() {
    constexpr std::size_t k_count = 8;
    constexpr std::size_t dimension = 37;
    std::array<float, dimension> base{};
    std::array<float, dimension> output{};
    std::array<float, dimension> reference{};
    std::array<std::array<float, dimension>, k_count> rows_storage{};
    std::array<const float*, k_count> rows{};
    std::array<float, k_count> weights{};
    std::array<slot_id_t, k_count> slots{};
    for (std::size_t d = 0; d < dimension; ++d) {
        base[d] = test_support::pattern(d, 1);
        for (std::size_t k = 0; k < k_count; ++k) rows_storage[k][d] = test_support::pattern(d, k + 2);
    }
    for (std::size_t k = 0; k < k_count; ++k) {
        rows[k] = rows_storage[k].data();
        weights[k] = (static_cast<float>(k) - 3.0f) * 0.03125f;
    }

    for (std::size_t active = 0; active <= k_count; ++active) {
        for (std::size_t k = 0; k < k_count; ++k) {
            slots[k] = k < active ? static_cast<slot_id_t>(100 + k) : -1;
            rows[k] = k < active ? rows_storage[k].data() : nullptr;
        }
        combine_fp32_scalar(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                            dimension, reference.data());
        combine_fp32(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                     dimension, output.data());
        float max_error = 0.0f;
        for (std::size_t d = 0; d < dimension; ++d) {
            max_error = std::max(max_error, std::fabs(output[d] - reference[d]));
        }
        test_support::require(max_error <= 1.0e-6f, "FP32 AVX2 result exceeds scalar tolerance");
        if (active == 0) {
            for (std::size_t d = 0; d < dimension; ++d) {
                test_support::require(test_support::bits(output[d]) == test_support::bits(base[d]),
                                      "all-masked output must preserve base bits");
            }
        }
    }
    return 0;
}
