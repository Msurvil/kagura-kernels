#pragma once

#include <cstddef>

namespace qhr::detail {

template<class T>
void scalar(T* row, std::size_t dimension, std::size_t block_size, T scale,
            const T* signs, bool inverse) noexcept;

#ifdef QHR_HAS_AVX2
template<class T>
void avx2(T* row, std::size_t dimension, std::size_t block_size, T scale,
          const T* signs, bool inverse) noexcept;
#endif

} // namespace qhr::detail
