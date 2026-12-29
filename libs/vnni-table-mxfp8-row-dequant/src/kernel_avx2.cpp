#include "vnni_table_mxfp8_row_dequant.hpp"

#include <array>

#if defined(__AVX2__) || defined(_MSC_VER)
#  include <immintrin.h>
#endif

namespace vnni_table_mxfp8::detail {

#if defined(__AVX2__) || defined(_MSC_VER)
namespace {

constexpr std::array<float, 256> make_lut() noexcept {
    std::array<float, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = decode_e4m3fn(static_cast<std::uint8_t>(i));
    }
    return table;
}

alignas(32) constexpr std::array<float, 256> kE4M3fnLut = make_lut();

constexpr std::array<float, 256> make_scale_lut() noexcept {
    std::array<float, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = decode_e8m0(static_cast<std::uint8_t>(i));
    }
    return table;
}

alignas(32) constexpr std::array<float, 256> kE8M0Lut = make_scale_lut();

inline __m256 decode_eight(const std::uint8_t* input) noexcept {
    const __m128i loaded = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input));
    const __m256i packed = _mm256_castsi128_si256(loaded);
    const __m256i reverse_bytes = _mm256_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80));
    const __m128i shuffled_bytes = _mm256_castsi256_si128(
        _mm256_shuffle_epi8(packed, reverse_bytes));
    const __m256i indices = _mm256_cvtepu8_epi32(shuffled_bytes);
    // The gather is a branchless 256-entry LUT. Four independent gathers are
    // used per MXFP8 scale block, keeping all decoded values in YMM registers.
    const __m256 decoded = _mm256_i32gather_ps(kE4M3fnLut.data(), indices, 4);
    return _mm256_permutevar8x32_ps(
        decoded, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
}

inline void store_bf16(__m256 values, std::uint16_t* output) noexcept {
    const __m256i bits = _mm256_castps_si256(values);
    const __m256i low = _mm256_and_si256(_mm256_srli_epi32(bits, 16),
                                        _mm256_set1_epi32(1));
    const __m256i rounded = _mm256_add_epi32(bits,
                                             _mm256_add_epi32(
                                                 _mm256_set1_epi32(0x7fff), low));
    const __m256i high = _mm256_srli_epi32(rounded, 16);
    const __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(high),
                                            _mm256_extracti128_si256(high, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(output), packed);
}

}  // namespace
#endif

void dequantize_rows_avx2(const std::uint8_t* packed,
                          const std::uint8_t* scales, std::size_t row_dim,
                          std::size_t batch, float* output) noexcept {
#if defined(__AVX2__) || defined(_MSC_VER)
    if (!valid_shape(row_dim, batch) || packed == nullptr || scales == nullptr ||
        output == nullptr) {
        return;
    }
    const std::size_t blocks = row_dim / kElementsPerScale;
    for (std::size_t row = 0; row < batch; ++row) {
        const std::uint8_t* row_packed = packed + row * row_dim;
        const std::uint8_t* row_scales = scales + row * blocks;
        float* row_output = output + row * row_dim;
        for (std::size_t block = 0; block < blocks; ++block) {
            const __m256 scale = _mm256_set1_ps(decode_e8m0(row_scales[block]));
            const std::size_t offset = block * kElementsPerScale;
            for (std::size_t group = 0; group < 4; ++group) {
                const __m256 values = _mm256_mul_ps(
                    decode_eight(row_packed + offset + group * 8), scale);
                _mm256_storeu_ps(row_output + offset + group * 8, values);
            }
        }
    }
#else
    dequantize_rows_scalar(packed, scales, row_dim, batch, output);
#endif
}

void dequantize_rows_bf16_avx2(const std::uint8_t* packed,
                               const std::uint8_t* scales,
                               std::size_t row_dim, std::size_t batch,
                               std::uint16_t* output) noexcept {
#if defined(__AVX2__) || defined(_MSC_VER)
    if (!valid_shape(row_dim, batch) || packed == nullptr || scales == nullptr ||
        output == nullptr) {
        return;
    }
    const std::size_t blocks = row_dim / kElementsPerScale;
    for (std::size_t row = 0; row < batch; ++row) {
        const std::uint8_t* row_packed = packed + row * row_dim;
        const std::uint8_t* row_scales = scales + row * blocks;
        std::uint16_t* row_output = output + row * row_dim;
        for (std::size_t block = 0; block < blocks; ++block) {
            const __m256 scale = _mm256_set1_ps(decode_e8m0(row_scales[block]));
            const std::size_t offset = block * kElementsPerScale;
            for (std::size_t group = 0; group < 4; ++group) {
                const __m256 values = _mm256_mul_ps(
                    decode_eight(row_packed + offset + group * 8), scale);
                store_bf16(values, row_output + offset + group * 8);
            }
        }
    }
#else
    dequantize_rows_bf16(packed, scales, row_dim, batch, output);
#endif
}

void weighted_gather_add_avx2(const std::uint8_t* packed,
                              const std::uint8_t* scales,
                              const float* weights, std::size_t row_dim,
                              std::size_t batch, const std::uint32_t* indices,
                              std::size_t count, float* output) noexcept {
#if defined(__AVX2__) || defined(_MSC_VER)
    if (!valid_shape(row_dim, batch) || packed == nullptr || scales == nullptr ||
        weights == nullptr || indices == nullptr || output == nullptr) {
        return;
    }
    const std::size_t blocks = row_dim / kElementsPerScale;
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        bool vector_safe = true;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            // A 32-bit gather reads four adjacent packed bytes. The final
            // three columns use the scalar tail to avoid crossing a row.
            if (indices[i + lane] >= row_dim ||
                indices[i + lane] > row_dim - 4) {
                vector_safe = false;
                break;
            }
        }
        if (!vector_safe) {
            for (std::size_t lane = 0; lane < 8; ++lane) {
                const std::uint32_t index = indices[i + lane];
                if (index >= row_dim) {
                    continue;
                }
                const std::size_t block = index / kElementsPerScale;
                float sum = 0.0f;
                for (std::size_t row = 0; row < batch; ++row) {
                    sum += weights[row] *
                           (decode_e4m3fn(packed[row * row_dim + index]) *
                            decode_e8m0(scales[row * blocks + block]));
                }
                output[i + lane] += sum;
            }
            continue;
        }
        const __m256i index_vector = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(indices + i));
        const __m256i word_indices = _mm256_srli_epi32(index_vector, 2);
        const __m256i byte_shifts = _mm256_slli_epi32(
            _mm256_and_si256(index_vector, _mm256_set1_epi32(3)), 3);
        __m256 sum = _mm256_setzero_ps();
        for (std::size_t row = 0; row < batch; ++row) {
            const auto* row_words = reinterpret_cast<const int*>(packed + row * row_dim);
            const __m256i words = _mm256_i32gather_epi32(row_words, word_indices, 4);
            const __m256i byte_values = _mm256_and_si256(
                _mm256_srlv_epi32(words, byte_shifts), _mm256_set1_epi32(0xff));
            const __m256 values = _mm256_i32gather_ps(
                kE4M3fnLut.data(), byte_values, 4);

            alignas(32) std::uint32_t scale_codes[8]{};
            _mm256_store_si256(reinterpret_cast<__m256i*>(scale_codes),
                               index_vector);
            for (std::size_t lane = 0; lane < 8; ++lane) {
                scale_codes[lane] =
                    scales[row * blocks + scale_codes[lane] / kElementsPerScale];
            }
            const __m256 scale_values = _mm256_i32gather_ps(
                kE8M0Lut.data(), _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(scale_codes)), 4);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(
                                         _mm256_mul_ps(values, scale_values),
                                         _mm256_set1_ps(weights[row])));
        }
        const __m256 previous = _mm256_loadu_ps(output + i);
        _mm256_storeu_ps(output + i, _mm256_add_ps(previous, sum));
    }
    for (; i < count; ++i) {
        const std::uint32_t index = indices[i];
        if (index >= row_dim) {
            continue;
        }
        const std::size_t block = index / kElementsPerScale;
        float sum = 0.0f;
        for (std::size_t row = 0; row < batch; ++row) {
            sum += weights[row] *
                   (decode_e4m3fn(packed[row * row_dim + index]) *
                    decode_e8m0(scales[row * blocks + block]));
        }
        output[i] += sum;
    }
#else
    if (!valid_shape(row_dim, batch) || packed == nullptr || scales == nullptr ||
        weights == nullptr || indices == nullptr || output == nullptr) {
        return;
    }
    const std::size_t blocks = row_dim / kElementsPerScale;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t index = indices[i];
        if (index >= row_dim) {
            continue;
        }
        const std::size_t block = index / kElementsPerScale;
        float sum = 0.0f;
        for (std::size_t row = 0; row < batch; ++row) {
            sum += weights[row] *
                   (decode_e4m3fn(packed[row * row_dim + index]) *
                    decode_e8m0(scales[row * blocks + block]));
        }
        output[i] += sum;
    }
#endif
}

}  // namespace vnni_table_mxfp8::detail
