#include "test_common.hpp"

#include <array>

int main() {
    masked_combiner::combine_fp32(nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr);

    std::array<float, 4> base{0.1f, -0.2f, 0.4f, 0.8f};
    std::array<float, 4> out{};
    masked_combiner::combine_fp32(base.data(), nullptr, nullptr, nullptr, 0, base.size(), out.data());
    for (std::size_t i = 0; i < base.size(); ++i) {
        test_support::require(out[i] == base[i], "zero-expert passthrough mismatch");
    }

    constexpr std::size_t k_count = 16;
    std::array<const float*, k_count> rows{};
    std::array<std::array<float, 4>, k_count> storage{};
    std::array<masked_combiner::slot_id_t, k_count> slots{};
    std::array<float, k_count> weights{};
    std::array<float, 4> scalar_out{};
    for (std::size_t k = 0; k < k_count; ++k) {
        slots[k] = static_cast<masked_combiner::slot_id_t>(k);
        weights[k] = 0.001f * static_cast<float>(k + 1);
        for (float& value : storage[k]) value = 0.01f * static_cast<float>(k + 1);
        rows[k] = storage[k].data();
    }
    masked_combiner::combine_fp32(base.data(), slots.data(), weights.data(), rows.data(), k_count,
                                   base.size(), out.data());
    masked_combiner::combine_fp32_scalar(base.data(), slots.data(), weights.data(), rows.data(),
                                          k_count, base.size(), scalar_out.data());
    for (std::size_t i = 0; i < base.size(); ++i) {
        test_support::require_close(out[i], scalar_out[i], 1.0e-6f,
                                    "16-expert boundary result mismatch");
    }
    return 0;
}
