#include "masked_combiner/combiner.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MASKED_COMBINER_AVX2 1
#elif defined(_MSC_VER) && (defined(__AVX2__) || defined(_M_AVX2))
#include <immintrin.h>
#define MASKED_COMBINER_AVX2 1
#else
#define MASKED_COMBINER_AVX2 0
#endif

namespace masked_combiner {
namespace {

inline std::size_t count_active(const slot_id_t* slots, std::size_t count) noexcept {
    std::size_t active = 0;
    for (std::size_t k = 0; k < count; ++k) {
        active += slots[k] >= 0 ? 1u : 0u;
    }
    return active;
}

inline std::size_t nth_active(const slot_id_t* slots, std::size_t count,
                              std::size_t ordinal) noexcept {
    for (std::size_t k = 0; k < count; ++k) {
        if (slots[k] >= 0 && ordinal-- == 0) {
            return k;
        }
    }
    return count;
}

inline float scalar_source(const float* row, std::size_t index) noexcept {
    return row[index];
}

inline float scalar_source(const std::uint16_t* row, std::size_t index) noexcept {
    return bf16_to_float(row[index]);
}

#if MASKED_COMBINER_AVX2
inline __m256 load_bf16x8(const std::uint16_t* source) noexcept {
    const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i*>(source));
    const __m256i words = _mm256_cvtepu16_epi32(halves);
    return _mm256_castsi256_ps(_mm256_slli_epi32(words, 16));
}

inline __m256 load_fp32x8(const float* source) noexcept {
    return _mm256_loadu_ps(source);
}

inline __m256i rne_bf16x8(__m256 value) noexcept {
    const __m256i bits = _mm256_castps_si256(value);
    const __m256i exponent = _mm256_and_si256(bits, _mm256_set1_epi32(0x7f800000));
    const __m256i fraction = _mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff));
    const __m256i is_exponent_max = _mm256_cmpeq_epi32(exponent, _mm256_set1_epi32(0x7f800000));
    const __m256i is_fraction_zero = _mm256_cmpeq_epi32(fraction, _mm256_setzero_si256());
    const __m256i is_nan = _mm256_andnot_si256(is_fraction_zero, is_exponent_max);

    const __m256i low_lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i rounded = _mm256_add_epi32(
        bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), low_lsb));
    const __m256i ordinary = _mm256_srli_epi32(rounded, 16);
    const __m256i quiet_nan = _mm256_or_si256(_mm256_srli_epi32(bits, 16),
                                               _mm256_set1_epi32(0x0040));
    return _mm256_blendv_epi8(ordinary, quiet_nan, is_nan);
}

inline void store_bf16x8(__m256 value, std::uint16_t* destination) noexcept {
    const __m256i words = rne_bf16x8(value);
    const __m128i low = _mm256_castsi256_si128(words);
    const __m128i high = _mm256_extracti128_si256(words, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(destination), _mm_packus_epi32(low, high));
}
#endif

template <typename Row, bool InputBF16, bool OutputBF16>
void combine_scalar_impl(const float* base, const slot_id_t* slots, const float* weights,
                         const Row* const* rows, std::size_t expert_count,
                         std::size_t dimension, void* output) noexcept {
    if (dimension == 0) {
        return;
    }
    auto* float_output = static_cast<float*>(output);
    auto* bf16_output = static_cast<std::uint16_t*>(output);
    for (std::size_t d = 0; d < dimension; ++d) {
        double value = static_cast<double>(base[d]);
        for (std::size_t k = 0; k < expert_count; ++k) {
            if (slots[k] >= 0) {
                const float source = InputBF16 ? bf16_to_float(rows[k][d]) : rows[k][d];
                value = std::fma(static_cast<double>(weights[k]),
                                 static_cast<double>(source), value);
            }
        }
        const float result = static_cast<float>(value);
        if constexpr (OutputBF16) {
            bf16_output[d] = float_to_bf16_rne(result);
        } else {
            float_output[d] = result;
        }
    }
}

#if MASKED_COMBINER_AVX2
template <typename Row, bool InputBF16, bool OutputBF16>
void combine_avx2_impl(const float* base, const slot_id_t* slots, const float* weights,
                       const Row* const* rows, std::size_t expert_count,
                       std::size_t dimension, void* output) noexcept {
    if (dimension == 0) {
        return;
    }
    const std::size_t active = count_active(slots, expert_count);
    auto* float_output = static_cast<float*>(output);
    auto* bf16_output = static_cast<std::uint16_t*>(output);

    if (active == 0) {
        if constexpr (OutputBF16) {
            for (std::size_t d = 0; d < dimension; ++d) {
                bf16_output[d] = float_to_bf16_rne(base[d]);
            }
        } else if (float_output != base) {
            std::memcpy(float_output, base, dimension * sizeof(float));
        }
        return;
    }

    const std::size_t vector_end = dimension & ~std::size_t(7);
    const auto load = [](const Row* row) noexcept -> __m256 {
        if constexpr (InputBF16) {
            return load_bf16x8(reinterpret_cast<const std::uint16_t*>(row));
        } else {
            return load_fp32x8(reinterpret_cast<const float*>(row));
        }
    };
    const auto store = [&](std::size_t index, __m256 value) noexcept {
        if constexpr (OutputBF16) {
            store_bf16x8(value, bf16_output + index);
        } else {
            _mm256_storeu_ps(float_output + index, value);
        }
    };

    std::size_t first = 0;
    std::size_t second = 0;
    std::size_t third = 0;
    std::size_t fourth = 0;
    if (active >= 1) first = nth_active(slots, expert_count, 0);
    if (active >= 2) second = nth_active(slots, expert_count, 1);
    if (active >= 3) third = nth_active(slots, expert_count, 2);
    if (active >= 4) fourth = nth_active(slots, expert_count, 3);
    const __m256 first_weight = active >= 1 ? _mm256_set1_ps(weights[first])
                                            : _mm256_setzero_ps();
    const __m256 second_weight = active >= 2 ? _mm256_set1_ps(weights[second])
                                             : _mm256_setzero_ps();
    const __m256 third_weight = active >= 3 ? _mm256_set1_ps(weights[third])
                                            : _mm256_setzero_ps();
    const __m256 fourth_weight = active >= 4 ? _mm256_set1_ps(weights[fourth])
                                             : _mm256_setzero_ps();

    for (std::size_t d = 0; d < vector_end; d += 8) {
        __m256 value = _mm256_loadu_ps(base + d);
        if (active <= 4) {
            if (active >= 1) {
                value = _mm256_fmadd_ps(load(rows[first] + d), first_weight, value);
            }
            if (active >= 2) {
                value = _mm256_fmadd_ps(load(rows[second] + d), second_weight, value);
            }
            if (active >= 3) {
                value = _mm256_fmadd_ps(load(rows[third] + d), third_weight, value);
            }
            if (active >= 4) {
                value = _mm256_fmadd_ps(load(rows[fourth] + d), fourth_weight, value);
            }
        } else {
            for (std::size_t k = 0; k < expert_count; ++k) {
                if (slots[k] >= 0) {
                    value = _mm256_fmadd_ps(load(rows[k] + d), _mm256_set1_ps(weights[k]), value);
                }
            }
        }
        store(d, value);
    }

    for (std::size_t d = vector_end; d < dimension; ++d) {
        float value = base[d];
        if (active <= 4) {
            if (active >= 1) value = std::fma(weights[first], scalar_source(rows[first], d), value);
            if (active >= 2) value = std::fma(weights[second], scalar_source(rows[second], d), value);
            if (active >= 3) value = std::fma(weights[third], scalar_source(rows[third], d), value);
            if (active >= 4) value = std::fma(weights[fourth], scalar_source(rows[fourth], d), value);
        } else {
            for (std::size_t k = 0; k < expert_count; ++k) {
                if (slots[k] >= 0) value = std::fma(weights[k], scalar_source(rows[k], d), value);
            }
        }
        if constexpr (OutputBF16) {
            bf16_output[d] = float_to_bf16_rne(value);
        } else {
            float_output[d] = value;
        }
    }
}
#endif

template <typename Row, bool InputBF16, bool OutputBF16>
void combine_dispatch(const float* base, const slot_id_t* slots, const float* weights,
                      const Row* const* rows, std::size_t expert_count,
                      std::size_t dimension, void* output) noexcept {
#if MASKED_COMBINER_AVX2
    combine_avx2_impl<Row, InputBF16, OutputBF16>(base, slots, weights, rows,
                                                   expert_count, dimension, output);
#else
    combine_scalar_impl<Row, InputBF16, OutputBF16>(base, slots, weights, rows,
                                                     expert_count, dimension, output);
#endif
}

}  // namespace

void combine_fp32(const float* base, const slot_id_t* slots, const float* weights,
                  const float* const* rows, std::size_t expert_count,
                  std::size_t dimension, float* output) noexcept {
    combine_dispatch<float, false, false>(base, slots, weights, rows, expert_count, dimension, output);
}

void combine_bf16(const float* base, const slot_id_t* slots, const float* weights,
                  const std::uint16_t* const* rows, std::size_t expert_count,
                  std::size_t dimension, float* output) noexcept {
    combine_dispatch<std::uint16_t, true, false>(base, slots, weights, rows,
                                                  expert_count, dimension, output);
}

void combine_fp32_to_bf16(const float* base, const slot_id_t* slots,
                          const float* weights, const float* const* rows,
                          std::size_t expert_count, std::size_t dimension,
                          std::uint16_t* output) noexcept {
    combine_dispatch<float, false, true>(base, slots, weights, rows, expert_count, dimension, output);
}

void combine_bf16_to_bf16(const float* base, const slot_id_t* slots,
                          const float* weights,
                          const std::uint16_t* const* rows,
                          std::size_t expert_count, std::size_t dimension,
                          std::uint16_t* output) noexcept {
    combine_dispatch<std::uint16_t, true, true>(base, slots, weights, rows,
                                                 expert_count, dimension, output);
}

void combine_fp32_scalar(const float* base, const slot_id_t* slots, const float* weights,
                         const float* const* rows, std::size_t expert_count,
                         std::size_t dimension, float* output) noexcept {
    combine_scalar_impl<float, false, false>(base, slots, weights, rows,
                                              expert_count, dimension, output);
}

void combine_bf16_scalar(const float* base, const slot_id_t* slots, const float* weights,
                         const std::uint16_t* const* rows, std::size_t expert_count,
                         std::size_t dimension, float* output) noexcept {
    combine_scalar_impl<std::uint16_t, true, false>(base, slots, weights, rows,
                                                    expert_count, dimension, output);
}

void combine_fp32_to_bf16_scalar(const float* base, const slot_id_t* slots,
                                 const float* weights, const float* const* rows,
                                 std::size_t expert_count, std::size_t dimension,
                                 std::uint16_t* output) noexcept {
    combine_scalar_impl<float, false, true>(base, slots, weights, rows,
                                             expert_count, dimension, output);
}

void combine_bf16_to_bf16_scalar(
    const float* base, const slot_id_t* slots, const float* weights,
    const std::uint16_t* const* rows, std::size_t expert_count,
    std::size_t dimension, std::uint16_t* output) noexcept {
    combine_scalar_impl<std::uint16_t, true, true>(base, slots, weights, rows,
                                                    expert_count, dimension, output);
}

}  // namespace masked_combiner
