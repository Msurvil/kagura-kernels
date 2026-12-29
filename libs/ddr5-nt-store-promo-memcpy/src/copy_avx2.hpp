#pragma once

#include <cstddef>

namespace ddr5::detail {

void stream_avx2(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept;
void regular_avx2(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept;

} // namespace ddr5::detail
