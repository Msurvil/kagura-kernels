#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace streamcopy::detail {

using State = std::array<std::uint32_t, 8>;
using Compressor = void (*)(State&, const std::byte*, std::size_t) noexcept;

void scalar_blocks(State& state, const std::byte* data, std::size_t count) noexcept;
Compressor compressor() noexcept;

} // namespace streamcopy::detail
