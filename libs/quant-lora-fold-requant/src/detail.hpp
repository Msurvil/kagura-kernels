#pragma once

#include "qlfr/fold.hpp"

#include <array>

namespace qlfr::detail {

using MxCodes = std::array<std::uint8_t, block_size>;

template<class T, class U>
bool overlaps(std::span<T> a, std::span<U> b) noexcept {
    if (a.empty() || b.empty()) {
        return false;
    }
    const auto x = reinterpret_cast<std::uintptr_t>(a.data());
    const auto y = reinterpret_cast<std::uintptr_t>(b.data());
    return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

Status encode(Format format, std::span<const float> values, std::span<std::uint8_t> bytes,
              bool simd) noexcept;

using AddBlock = void (*)(float*, const float*, const float*, std::size_t, std::size_t,
                          std::size_t, float) noexcept;

void add_scalar(float* block, const float* b, const float* a, std::size_t rank,
                std::size_t stride, std::size_t count, float scale) noexcept;

#ifdef QLFR_AVX2
int scan_q8(std::span<const float> x, int first, int end, double& best, int& winner) noexcept;

void add_avx2(float* block, const float* b, const float* a, std::size_t rank,
              std::size_t stride, std::size_t count, float scale) noexcept;
#endif

} // namespace qlfr::detail
