#pragma once

#include "ocs/formats.hpp"
#include "ocs/split.hpp"

#include <functional>
#include <limits>
#include <stdexcept>

namespace ocs::detail {

inline void check_columns(std::size_t cols) {
    if (!cols || cols > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("column count must fit a nonzero uint32_t");
}

inline void check_shape(MatrixView matrix) {
    check_columns(matrix.cols);
    if (!matrix.rows || matrix.data.size() / matrix.cols != matrix.rows ||
        matrix.data.size() % matrix.cols != 0)
        throw std::invalid_argument("invalid matrix dimensions");
}

inline bool overlaps(std::span<const float> a, std::span<const float> b) noexcept {
    if (a.empty() || b.empty()) return false;
    std::less<const float*> before;
    return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

inline float decode_outlier(std::uint16_t code, OutlierFormat type) noexcept {
    return type == OutlierFormat::fp16 ? from_fp16(code) : from_bf16(code);
}

template<int Bits>
inline float decode_bulk(const std::uint8_t* codes, std::size_t j, float scale) noexcept {
    constexpr int per_byte = 8 / Bits;
    constexpr int bias = 1 << (Bits - 1);
    const int code = (codes[j / per_byte] >> (Bits * (j % per_byte))) & (2 * bias - 1);
    return static_cast<float>(code - bias) * scale;
}

inline float reduce(const float* lanes) noexcept {
    const float low = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    const float high = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    return low + high;
}

#ifdef OCS_HAVE_AVX2
void gemv_avx2(const PackedWeights&, std::span<const float>, std::span<const float>,
               std::span<float>) noexcept;
#endif

} // namespace ocs::detail
