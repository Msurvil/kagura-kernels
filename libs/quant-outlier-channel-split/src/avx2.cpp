#include "detail.hpp"

#include <cstring>
#include <immintrin.h>

namespace ocs::detail {
namespace {

// Reconstruct finite half values exactly without requiring a separate FP16 ISA.
inline __m256 expand_half(const std::uint16_t* src, OutlierFormat format) noexcept {
    __m128i packed;
    std::memcpy(&packed, src, sizeof(packed));
    const auto words = _mm256_cvtepu16_epi32(packed);
    if (format == OutlierFormat::bf16)
        return _mm256_castsi256_ps(_mm256_slli_epi32(words, 16));

    const auto mag = _mm256_and_si256(words, _mm256_set1_epi32(0x7fff));
    const auto sign = _mm256_slli_epi32(_mm256_and_si256(words, _mm256_set1_epi32(0x8000)), 16);
    const auto normal = _mm256_add_epi32(_mm256_slli_epi32(mag, 13), _mm256_set1_epi32(112 << 23));
    const auto sub = _mm256_mul_ps(_mm256_cvtepi32_ps(mag), _mm256_set1_ps(0x1p-24f));
    const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(1024), mag);
    const auto value = _mm256_blendv_epi8(normal, _mm256_castps_si256(sub), mask);
    return _mm256_castsi256_ps(_mm256_or_si256(sign, value));
}

template<int Bits>
inline __m256 expand_codes(const std::uint8_t* src, __m256 scale) noexcept {
    // Exactly eight codes fit in one 32-bit or 16-bit load, even at a row boundary.
    int word = 0;
    std::memcpy(&word, src, Bits);
    const auto shift = _mm256_setr_epi32(0, Bits, 2 * Bits, 3 * Bits, 4 * Bits,
                                         5 * Bits, 6 * Bits, 7 * Bits);
    const auto fields = _mm256_srlv_epi32(_mm256_set1_epi32(word), shift);
    const auto codes = _mm256_and_si256(fields, _mm256_set1_epi32((1 << Bits) - 1));
    const auto q = _mm256_sub_epi32(codes, _mm256_set1_epi32(1 << (Bits - 1)));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale);
}

template<int Bits>
void run(const PackedWeights& w, std::span<const float> out,
         std::span<const float> bulk, std::span<float> y) noexcept {
    constexpr auto block = PackedWeights::block_size;
    constexpr int per_byte = 8 / Bits;
    for (std::size_t i = 0; i < w.rows(); ++i) {
        auto acc = _mm256_setzero_ps();
        alignas(32) float lanes[8];
        std::size_t j = 0;
        for (; j + 8 <= out.size(); j += 8) {
            const auto* codes = w.outliers().data() + i * out.size() + j;
            const auto values = expand_half(codes, w.format().outlier);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(values, _mm256_loadu_ps(out.data() + j)));
        }
        if (j < out.size()) {
            _mm256_store_ps(lanes, acc);
            for (; j < out.size(); ++j) {
                const auto code = w.outliers()[i * out.size() + j];
                lanes[j % 8] += decode_outlier(code, w.format().outlier) * out[j];
            }
            acc = _mm256_load_ps(lanes);
        }

        const auto codes = w.codes().subspan(i * w.bytes_per_row(), w.bytes_per_row());
        const auto scales = w.scales().subspan(i * w.blocks_per_row(), w.blocks_per_row());
        j = 0;
        for (; j + block <= bulk.size(); j += block) {
            const auto scale = _mm256_set1_ps(scales[j / block]);
            for (std::size_t k = 0; k < block; k += 8) {
                const auto values = expand_codes<Bits>(codes.data() + (j + k) / per_byte, scale);
                const auto x = _mm256_loadu_ps(bulk.data() + j + k);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(values, x));
            }
        }
        for (; j + 8 <= bulk.size(); j += 8) {
            const auto scale = _mm256_set1_ps(scales[j / block]);
            const auto values = expand_codes<Bits>(codes.data() + j / per_byte, scale);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(values, _mm256_loadu_ps(bulk.data() + j)));
        }
        _mm256_store_ps(lanes, acc);
        for (; j < bulk.size(); ++j)
            lanes[j % 8] += decode_bulk<Bits>(codes.data(), j, scales[j / block]) * bulk[j];
        y[i] = reduce(lanes);
    }
}

} // namespace

void gemv_avx2(const PackedWeights& w, std::span<const float> out,
               std::span<const float> bulk, std::span<float> y) noexcept {
    if (w.format().bulk == BulkFormat::q4) run<4>(w, out, bulk, y);
    else run<2>(w, out, bulk, y);
}

} // namespace ocs::detail
