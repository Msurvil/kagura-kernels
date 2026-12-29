#include "test_common.hpp"

#include <array>

using masked_combiner::bf16_to_float;
using masked_combiner::float_to_bf16_rne;

static float from_bits(std::uint32_t bits) noexcept {
    return std::bit_cast<float>(bits);
}

int main() {
    test_support::require(float_to_bf16_rne(from_bits(0x3f808000u)) == 0x3f80u,
                          "even halfway must stay even");
    test_support::require(float_to_bf16_rne(from_bits(0x3f818000u)) == 0x3f82u,
                          "odd halfway must round upward");
    test_support::require(float_to_bf16_rne(from_bits(0xbf808000u)) == 0xbf80u,
                          "negative halfway must tie to even");
    test_support::require(float_to_bf16_rne(from_bits(0x7f800000u)) == 0x7f80u,
                          "infinity must remain infinity");
    const std::uint16_t quiet_nan = float_to_bf16_rne(from_bits(0x7f812345u));
    test_support::require((quiet_nan & 0x7f80u) == 0x7f80u && (quiet_nan & 0x007fu) != 0,
                          "NaN must remain a NaN");
    test_support::require((quiet_nan & 0x0040u) != 0, "NaN must be quiet");
    test_support::require(float_to_bf16_rne(bf16_to_float(0x4123u)) == 0x4123u,
                          "BF16 round-trip must preserve representable values");

    constexpr std::size_t dimension = 17;
    std::array<float, dimension> base{};
    std::array<std::uint16_t, dimension> row{};
    std::array<const std::uint16_t*, 1> rows{row.data()};
    const std::array<masked_combiner::slot_id_t, 1> slots{1};
    const std::array<float, 1> weights{0.25f};
    std::array<float, dimension> out{};
    for (std::size_t d = 0; d < dimension; ++d) {
        base[d] = test_support::pattern(d, 31);
        row[d] = float_to_bf16_rne(test_support::pattern(d, 37));
    }
    masked_combiner::combine_bf16(base.data(), slots.data(), weights.data(), rows.data(), 1,
                                   dimension, out.data());
    for (std::size_t d = 0; d < dimension; ++d) {
        const float expected = base[d] + weights[0] * bf16_to_float(row[d]);
        test_support::require_close(out[d], expected, 1.0e-6f, "BF16 source decode mismatch");
    }

    std::array<float, 8> tie_base{};
    std::array<std::uint16_t, 8> tie_output{};
    tie_base[0] = from_bits(0x3f808000u);
    tie_base[1] = from_bits(0x3f818000u);
    tie_base[2] = from_bits(0xbf808000u);
    tie_base[3] = from_bits(0x7f812345u);
    tie_base[4] = from_bits(0x7fc12345u);
    tie_base[5] = from_bits(0x00018000u);
    tie_base[6] = -0.0f;
    tie_base[7] = 1.0f;
    const std::array<masked_combiner::slot_id_t, 1> no_slots{-1};
    const std::array<float, 1> no_weights{0.0f};
    const std::array<const float*, 1> no_rows{nullptr};
    masked_combiner::combine_fp32_to_bf16(tie_base.data(), no_slots.data(), no_weights.data(),
                                          no_rows.data(), 1, tie_base.size(), tie_output.data());
    for (std::size_t d = 0; d < tie_base.size(); ++d) {
        test_support::require(tie_output[d] == float_to_bf16_rne(tie_base[d]),
                              "vector BF16 tie conversion mismatch");
    }
    return 0;
}
