#pragma once

#include "prefill/rows.hpp"

namespace prefill::detail {

void copy_avx2(const void* src, void* dst, std::size_t bytes) noexcept;
void add_avx2(const float* src, float* dst, std::size_t width, float gate) noexcept;
void add_avx2(const BFloat16* src, float* dst, std::size_t width, float gate) noexcept;

} // namespace prefill::detail
