#pragma once
#include <vnni_draft/draft.hpp>

namespace vnni_draft::detail {

// Twice the E2M1 value keeps all dot products integral within a block.
inline constexpr std::int8_t twice[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// Keep the exponent edge cases out of the inner loop.
inline constexpr auto scales = [] {
    std::array<float, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i)
        table[i] = scale_for(static_cast<std::uint8_t>(i));
    return table;
}();

using Kernel = float (*)(const Mxfp4*, const Q8*, std::size_t) noexcept;
Kernel resolve(Backend backend);
float avx2_dot(const Mxfp4*, const Q8*, std::size_t) noexcept;
float vnni_dot(const Mxfp4*, const Q8*, std::size_t) noexcept;
void quantize_block(const float* x, std::size_t n, Q8& out) noexcept;
void decode(const Mxfp4* weights, float* out, std::size_t length) noexcept;
void validate(const Model& model);

} // namespace vnni_draft::detail
