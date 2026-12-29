#include "test_common.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

using masked_combiner::combine_bf16;
using masked_combiner::combine_bf16_scalar;
using masked_combiner::combine_fp32;
using masked_combiner::combine_fp32_scalar;
using masked_combiner::combine_fp32_to_bf16;
using masked_combiner::combine_fp32_to_bf16_scalar;
using masked_combiner::float_to_bf16_rne;
using masked_combiner::slot_id_t;

int main() {
    constexpr std::size_t k_count = 6;
    constexpr std::size_t dimension = 53;
    std::array<float, dimension> base{};
    std::array<float, dimension> fast{};
    std::array<float, dimension> reference{};
    std::array<std::uint16_t, dimension> bf16_fast{};
    std::array<std::uint16_t, dimension> bf16_reference{};
    std::array<std::array<float, dimension>, k_count> rows_storage{};
    std::array<std::array<std::uint16_t, dimension>, k_count> bf16_rows_storage{};
    std::array<const float*, k_count> rows{};
    std::array<const std::uint16_t*, k_count> bf16_rows{};
    std::array<float, k_count> weights{};
    const std::array<slot_id_t, k_count> slots{4, -1, 8, 11, -1, 15};
    for (std::size_t d = 0; d < dimension; ++d) {
        base[d] = test_support::pattern(d, 71);
        for (std::size_t k = 0; k < k_count; ++k) {
            rows_storage[k][d] = test_support::pattern(d + 3, k + 83) * 0.03125f;
            bf16_rows_storage[k][d] = float_to_bf16_rne(rows_storage[k][d]);
        }
    }
    for (std::size_t k = 0; k < k_count; ++k) {
        rows[k] = rows_storage[k].data();
        bf16_rows[k] = bf16_rows_storage[k].data();
        weights[k] = (static_cast<float>(k) - 2.0f) * 0.0078125f;
    }

    combine_fp32_scalar(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                        dimension, reference.data());
    combine_fp32(base.data(), slots.data(), weights.data(), rows.data(), k_count, dimension,
                 fast.data());
    float max_error = 0.0f;
    for (std::size_t d = 0; d < dimension; ++d) {
        max_error = std::max(max_error, std::fabs(fast[d] - reference[d]));
    }
    test_support::require(max_error <= 1.0e-6f, "random FP32 parity exceeded 1e-6");

    combine_fp32_to_bf16_scalar(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                                dimension, bf16_reference.data());
    combine_fp32_to_bf16(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                         dimension, bf16_fast.data());
    for (std::size_t d = 0; d < dimension; ++d) {
        test_support::require(bf16_fast[d] == float_to_bf16_rne(fast[d]),
                              "vector BF16 rounding must match scalar converter");
        test_support::require(bf16_fast[d] == bf16_reference[d],
                              "BF16 output must match scalar reference");
    }

    std::array<float, dimension> bf16_result{};
    std::array<float, dimension> bf16_gold{};
    combine_bf16(base.data(), slots.data(), weights.data(), bf16_rows.data(), k_count, dimension,
                 bf16_result.data());
    combine_bf16_scalar(base.data(), slots.data(), weights.data(), bf16_rows.data(), k_count,
                        dimension, bf16_gold.data());
    for (std::size_t d = 0; d < dimension; ++d) {
        test_support::require_close(bf16_result[d], bf16_gold[d], 1.0e-6f,
                                    "BF16 random parity exceeded tolerance");
    }
    return 0;
}
