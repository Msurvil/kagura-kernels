#pragma once

#include <cstddef>
#include <span>

namespace prefill::detail {

// Each dimension contains this many consecutive blocks. An accumulator
// stays in its lane for the entire dot product, including odd dimensions.
inline constexpr std::size_t width = 16;

template<class T>
using TileKernel = void (*)(std::span<const float>, const float*, const float*, T*) noexcept;

// The first array is either means or maxima. A non-null minima array
// requests the bounding-box score.
template<class T>
void scalar_tile(std::span<const float> q, const float* values, const float* minima,
                 T* out) noexcept;

#if PREFILL_HAS_AVX2
template<class T>
void avx2_tile(std::span<const float> q, const float* values, const float* minima,
               T* out) noexcept;
#endif

} // namespace prefill::detail
