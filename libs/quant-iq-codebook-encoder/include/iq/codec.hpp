#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace iq {

inline constexpr std::size_t block_size = 256;
inline constexpr std::size_t vector_size = 8;
inline constexpr std::size_t subblock_size = 16;

enum class format { ternary, quaternary };

template<format F>
struct block {
    static constexpr format kind = F;
    std::array<std::uint8_t, F == format::ternary ? 48 : 64> bytes{};
};

using block15 = block<format::ternary>;
using block20 = block<format::quaternary>;
static_assert(sizeof(block15) == 48 && sizeof(block20) == 64);

enum class backend { automatic, scalar, avx2 };

struct options {
    unsigned iterations = 2;
    backend search = backend::automatic;
};

[[nodiscard]] bool avx2_available() noexcept;

// The lowest one (ternary) or four (quaternary) bits of signs are used.
using vector8 = std::array<std::int8_t, vector_size>;
[[nodiscard]] vector8 codeword(format kind, std::uint8_t index, std::uint8_t signs) noexcept;

// Each span must cover exactly one block. Empty importance means uniform weights.
// On failure the destination is unchanged.
[[nodiscard]] bool encode(std::span<const float> values, block15& output,
                          std::span<const float> importance = {}, options config = {}) noexcept;
[[nodiscard]] bool encode(std::span<const float> values, block20& output,
                          std::span<const float> importance = {}, options config = {}) noexcept;
[[nodiscard]] bool decode(const block15& input, std::span<float> output) noexcept;
[[nodiscard]] bool decode(const block20& input, std::span<float> output) noexcept;

} // namespace iq
