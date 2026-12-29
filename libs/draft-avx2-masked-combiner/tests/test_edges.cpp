#include "test_common.hpp"

#include <array>
#include <cstring>

using masked_combiner::combine_fp32;
using masked_combiner::slot_id_t;

int main() {
    constexpr std::size_t k_count = 4;
    const std::array<std::size_t, 5> dimensions{1, 7, 8, 9, 15};
    std::array<float, 15> base{};
    std::array<float, 15> out{};
    std::array<float, 15> row0{};
    std::array<float, 15> row1{};
    std::array<const float*, k_count> rows{row0.data(), nullptr, row1.data(), nullptr};
    const std::array<float, k_count> weights{0.5f, 4.0f, -0.25f, 8.0f};
    const std::array<slot_id_t, k_count> slots{5, -1, 9, -1};
    for (std::size_t d = 0; d < base.size(); ++d) {
        base[d] = 1.0f + static_cast<float>(d) * 0.125f;
        row0[d] = static_cast<float>(d) * 0.25f;
        row1[d] = -static_cast<float>(d) * 0.5f;
    }
    for (const std::size_t dimension : dimensions) {
        std::fill(out.begin(), out.end(), -99.0f);
        combine_fp32(base.data(), slots.data(), weights.data(), rows.data(), k_count, dimension,
                     out.data());
        for (std::size_t d = 0; d < dimension; ++d) {
            const float expected = base[d] + weights[0] * row0[d] + weights[2] * row1[d];
            test_support::require_close(out[d], expected, 1.0e-6f, "tail result mismatch");
        }
    }

    std::array<float, 15> passthrough{};
    const std::array<slot_id_t, k_count> all_masked{-1, -2, -3, -4};
    std::array<const float*, k_count> null_rows{};
    combine_fp32(base.data(), all_masked.data(), weights.data(), null_rows.data(), k_count,
                 base.size(), passthrough.data());
    test_support::require(std::memcmp(base.data(), passthrough.data(), sizeof(base)) == 0,
                          "negative slots must skip null rows");
    return 0;
}
