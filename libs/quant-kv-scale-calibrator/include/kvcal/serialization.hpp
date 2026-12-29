#pragma once

#include "kvcal/quant.hpp"

namespace kvcal {

std::uint32_t crc32c(std::span<const std::uint8_t> bytes) noexcept;
std::vector<std::uint8_t> serialize(const ScaleTable& table);
ScaleTable deserialize(std::span<const std::uint8_t> bytes);

} // namespace kvcal
