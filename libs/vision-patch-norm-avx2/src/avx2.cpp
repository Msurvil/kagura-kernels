#include "scalar.hpp"

#include <immintrin.h>

namespace vision_patch_norm::detail {
namespace {

struct Eight {
    __m256d lo;
    __m256d hi;
};

inline Eight expand(const std::uint8_t* input) noexcept {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input));
    const auto words = _mm256_cvtepu8_epi32(bytes);
    return {_mm256_cvtepi32_pd(_mm256_castsi256_si128(words)),
            _mm256_cvtepi32_pd(_mm256_extracti128_si256(words, 1))};
}

inline void accumulate(Eight& sum, Eight base, Eight next, __m256d weight) noexcept {
    sum.lo = _mm256_fmadd_pd(_mm256_sub_pd(next.lo, base.lo), weight, sum.lo);
    sum.hi = _mm256_fmadd_pd(_mm256_sub_pd(next.hi, base.hi), weight, sum.hi);
}

inline void store(double* output, Eight values) noexcept {
    _mm256_storeu_pd(output, values.lo);
    _mm256_storeu_pd(output + 4, values.hi);
}

void filter_vertical(const Row& row) noexcept {
    std::size_t x = 0;
    for (; x + 16 <= row.samples; x += 16) {
        const auto* src = row.source + x;
        const Eight a = expand(src);
        const Eight b = expand(src + 8);
        Eight first = a;
        Eight second = b;
        for (std::size_t i = 1; i < row.vertical.count; ++i) {
            const auto weight = _mm256_set1_pd(row.vertical.weights[i]);
            const auto* next = src + i * row.stride;
            accumulate(first, a, expand(next), weight);
            accumulate(second, b, expand(next + 8), weight);
        }
        store(row.filtered + x, first);
        store(row.filtered + x + 8, second);
    }
    for (; x + 8 <= row.samples; x += 8) {
        const Eight base = expand(row.source + x);
        Eight sum = base;
        for (std::size_t i = 1; i < row.vertical.count; ++i) {
            accumulate(sum, base, expand(row.source + x + i * row.stride),
                       _mm256_set1_pd(row.vertical.weights[i]));
        }
        store(row.filtered + x, sum);
    }
    for (; x < row.samples; ++x) {
        row.filtered[x] = vertical_sample(row, x);
    }
    row.filtered[row.samples] = 0.0;
}

struct Normalizer {
    __m256d mean;
    __m256d stddev;

    explicit Normalizer(const Options& opt) noexcept
        : mean(_mm256_setr_pd(opt.mean[0], opt.mean[1], opt.mean[2], 0.0)),
          stddev(_mm256_setr_pd(opt.stddev[0], opt.stddev[1], opt.stddev[2], 1.0)) {}

    // Lanes 0..2 are RGB. The fourth lane reads either the next red value
    // or the extra element in the workspace, never beyond a source row.
    __m128 pixel(const Row& row, std::size_t x) const noexcept {
        const Window& w = row.horizontal[x];
        const double* p = row.filtered + 3 * w.first;
        const auto base = _mm256_loadu_pd(p);
        auto sum = base;
        for (std::size_t i = 1; i < w.count; ++i) {
            const auto delta = _mm256_sub_pd(_mm256_loadu_pd(p + 3 * i), base);
            sum = _mm256_fmadd_pd(delta, _mm256_set1_pd(w.weights[i]), sum);
        }
        const auto full = _mm256_set1_pd(255.0);
        const auto clipped = _mm256_min_pd(full, _mm256_max_pd(_mm256_setzero_pd(), sum));
        const auto centered = _mm256_sub_pd(_mm256_div_pd(clipped, full), mean);
        return _mm256_cvtpd_ps(_mm256_div_pd(centered, stddev));
    }
};

inline void write_four(float* dest, __m128 values) noexcept {
    _mm_storeu_ps(dest, values);
}

inline void write_four(BFloat16* dest, __m128 values) noexcept {
    // Validated inputs produce finite numbers or FP32 overflow to infinity.
    const auto bits = _mm_castps_si128(values);
    const auto odd = _mm_and_si128(_mm_srli_epi32(bits, 16), _mm_set1_epi32(1));
    const auto bias = _mm_add_epi32(odd, _mm_set1_epi32(0x7fff));
    const auto rounded = _mm_srli_epi32(_mm_add_epi32(bits, bias), 16);
    const auto packed = _mm_packus_epi32(rounded, rounded);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dest), packed);
}

template <class T>
void vector_row(const Row& row, void* output) noexcept {
    filter_vertical(row);
    const Normalizer normalize(row.options);
    const auto width = static_cast<std::size_t>(row.options.width);
    const auto plane = row.plane_size;
    for (std::size_t block = 0; block < width / row.block_width; ++block) {
        T* dest = static_cast<T*>(output) + block * 3 * plane;
        const auto start = block * row.block_width;
        std::size_t x = 0;
        for (; x + 4 <= row.block_width; x += 4) {
            auto r = normalize.pixel(row, start + x);
            auto g = normalize.pixel(row, start + x + 1);
            auto b = normalize.pixel(row, start + x + 2);
            auto unused = normalize.pixel(row, start + x + 3);
            _MM_TRANSPOSE4_PS(r, g, b, unused);
            write_four(dest + x, r);
            write_four(dest + plane + x, g);
            write_four(dest + 2 * plane + x, b);
        }
        for (; x < row.block_width; ++x) {
            float pixel[4];
            _mm_storeu_ps(pixel, normalize.pixel(row, start + x));
            for (std::size_t c = 0; c < 3; ++c) {
                if constexpr (std::is_same_v<T, float>) {
                    dest[c * plane + x] = pixel[c];
                } else {
                    dest[c * plane + x] = to_bfloat16(pixel[c]);
                }
            }
        }
    }
}

} // namespace

Kernel avx2_kernel(bool bf16, bool scalar) noexcept {
    if (scalar) {
        return bf16 ? scalar_row<BFloat16> : scalar_row<float>;
    }
    return bf16 ? vector_row<BFloat16> : vector_row<float>;
}

} // namespace vision_patch_norm::detail
