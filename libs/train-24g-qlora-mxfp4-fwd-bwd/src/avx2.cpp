#include "scalar.hpp"

#include <immintrin.h>

namespace qlora::detail {
namespace {

inline __m256 load(const float* p) noexcept {
    return _mm256_loadu_ps(p);
}

inline __m256 load(const BFloat16* p) noexcept {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
}

inline __m256 expand(__m128i bytes, __m256 scale) noexcept {
    const auto codes = _mm256_cvtepu8_epi32(bytes);
    const auto lut = _mm256_setr_ps(0, 0.5f, 1, 1.5f, 2, 3, 4, 6);
    // Permutation uses just the three magnitude bits. Move bit 3 to the FP sign.
    const auto magnitude = _mm256_permutevar8x32_ps(lut, codes);
    const auto sign = _mm256_slli_epi32(_mm256_and_si256(codes, _mm256_set1_epi32(8)), 28);
    return _mm256_mul_ps(_mm256_xor_ps(magnitude, _mm256_castsi256_ps(sign)), scale);
}

struct Vectors {
    __m256 w0, w1, w2, w3;
};

inline Vectors unpack(const Block& block) noexcept {
    const auto data = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.data.data()));
    const auto scale = _mm256_set1_ps(e8m0(block.scale));
    const auto mask = _mm_set1_epi8(15);
    const auto lo = _mm_and_si128(data, mask);
    const auto hi = _mm_and_si128(_mm_srli_epi16(data, 4), mask);
    const auto first = _mm_unpacklo_epi8(lo, hi);
    const auto second = _mm_unpackhi_epi8(lo, hi);
    return {expand(first, scale), expand(_mm_srli_si128(first, 8), scale),
            expand(second, scale), expand(_mm_srli_si128(second, 8), scale)};
}

inline float reduce(__m256 sum) noexcept {
    const auto pair = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    const auto quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    return _mm_cvtss_f32(_mm_add_ss(quad, _mm_shuffle_ps(quad, quad, 0x55)));
}

struct Avx2 {
    template<class T>
    static float dot(const T* row, const float* x, std::size_t size) noexcept {
        auto sum = _mm256_setzero_ps();
        std::size_t j = 0;
        for (; j + 8 <= size; j += 8)
            sum = _mm256_fmadd_ps(load(row + j), load(x + j), sum);
        if (j == size) return reduce(sum);
        float lanes[8];
        _mm256_storeu_ps(lanes, sum);
        for (; j < size; ++j)
            lanes[j % 8] = std::fma(static_cast<float>(row[j]), x[j], lanes[j % 8]);
        return reduce_lanes(lanes);
    }

    template<class T>
    static void add(float* out, const T* row, float factor, std::size_t size) noexcept {
        const auto scale = _mm256_set1_ps(factor);
        std::size_t j = 0;
        for (; j + 8 <= size; j += 8)
            _mm256_storeu_ps(out + j, _mm256_fmadd_ps(load(row + j), scale, load(out + j)));
        Scalar<float>::add(out + j, row + j, factor, size - j);
    }

    static void forward_row(const Block* row, const float* x, std::size_t k,
                            std::size_t count, float* sums) noexcept {
        __m256 acc[tile_size]{};
        std::size_t offset = 0;
        for (; offset + block_size <= k; offset += block_size) {
            const auto w = unpack(row[offset / block_size]);
            for (std::size_t t = 0; t < count; ++t) {
                const float* p = x + t * k + offset;
                auto sum = _mm256_fmadd_ps(w.w0, load(p), acc[t]);
                sum = _mm256_fmadd_ps(w.w1, load(p + 8), sum);
                sum = _mm256_fmadd_ps(w.w2, load(p + 16), sum);
                acc[t] = _mm256_fmadd_ps(w.w3, load(p + 24), sum);
            }
        }
        for (std::size_t t = 0; t < count; ++t) {
            if (offset == k) {
                sums[t] = reduce(acc[t]);
                continue;
            }
            // Only valid columns may participate, even for an overflowing scale.
            const auto& block = row[offset / block_size];
            float lanes[8];
            _mm256_storeu_ps(lanes, acc[t]);
            for (std::size_t j = 0; j < k - offset; ++j) {
                const float w = e8m0(block.scale) * e2m1(block.code(j));
                lanes[j % 8] = std::fma(w, x[t * k + offset + j], lanes[j % 8]);
            }
            sums[t] = reduce_lanes(lanes);
        }
    }

    static void backward_row(const Block* row, const float* dy, float* dx, std::size_t n,
                             std::size_t k, std::size_t count) noexcept {
        std::size_t offset = 0;
        for (; offset + block_size <= k; offset += block_size) {
            const auto w = unpack(row[offset / block_size]);
            for (std::size_t t = 0; t < count; ++t) {
                const auto d = _mm256_set1_ps(dy[t * n]);
                float* p = dx + t * k + offset;
                _mm256_storeu_ps(p, _mm256_fmadd_ps(w.w0, d, load(p)));
                _mm256_storeu_ps(p + 8, _mm256_fmadd_ps(w.w1, d, load(p + 8)));
                _mm256_storeu_ps(p + 16, _mm256_fmadd_ps(w.w2, d, load(p + 16)));
                _mm256_storeu_ps(p + 24, _mm256_fmadd_ps(w.w3, d, load(p + 24)));
            }
        }
        if (offset < k) {
            const auto& block = row[offset / block_size];
            for (std::size_t j = 0; j < k - offset; ++j) {
                const float w = e8m0(block.scale) * e2m1(block.code(j));
                for (std::size_t t = 0; t < count; ++t) {
                    auto& out = dx[t * k + offset + j];
                    out = std::fma(w, dy[t * n], out);
                }
            }
        }
    }
};

} // namespace

template<Adapter T>
void run_native(const Job<T>& job, bool vectorize) noexcept {
    if (vectorize) run<Avx2>(job);
    else run<Scalar<float>>(job); // Scalar hardware FMA baseline on the same CPU
}

template void run_native(const Job<float>&, bool) noexcept;
template void run_native(const Job<BFloat16>&, bool) noexcept;

} // namespace qlora::detail
