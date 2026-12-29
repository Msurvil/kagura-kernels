#pragma once

#include <cstdint>

namespace moe::detail {

float dot_avx2(const float* x, const float* y, std::uint32_t n) noexcept;

} // namespace moe::detail
