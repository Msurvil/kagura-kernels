#include "kernels.hpp"

#include <immintrin.h>

namespace qhr::detail {
namespace {

template<class T> struct Pack;

// For each pair (a,b), partner + lane * (+1,-1) gives (a+b,a-b).
// The product by a sign is exact, so FMA rounds once per butterfly.
template<> struct Pack<float> {
    using V = __m256;
    static constexpr std::size_t width = 8;

    static V load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, V x) { _mm256_storeu_ps(p, x); }
    static V broadcast(float x) { return _mm256_set1_ps(x); }
    static V add(V a, V b) { return _mm256_add_ps(a, b); }
    static V sub(V a, V b) { return _mm256_sub_ps(a, b); }
    static V mul(V a, V b) { return _mm256_mul_ps(a, b); }

    static V butterfly(V x) {
        const V s1 = _mm256_setr_ps(1,-1, 1,-1, 1,-1, 1,-1);
        const V s2 = _mm256_setr_ps(1, 1,-1,-1, 1, 1,-1,-1);
        const V s4 = _mm256_setr_ps(1, 1, 1, 1,-1,-1,-1,-1);
        x = _mm256_fmadd_ps(x, s1, _mm256_permute_ps(x, 0xb1));
        x = _mm256_fmadd_ps(x, s2, _mm256_permute_ps(x, 0x4e));
        const auto swap = _mm256_setr_epi32(4,5,6,7,0,1,2,3);
        return _mm256_fmadd_ps(x, s4, _mm256_permutevar8x32_ps(x, swap));
    }
};

template<> struct Pack<double> {
    using V = __m256d;
    static constexpr std::size_t width = 4;

    static V load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, V x) { _mm256_storeu_pd(p, x); }
    static V broadcast(double x) { return _mm256_set1_pd(x); }
    static V add(V a, V b) { return _mm256_add_pd(a, b); }
    static V sub(V a, V b) { return _mm256_sub_pd(a, b); }
    static V mul(V a, V b) { return _mm256_mul_pd(a, b); }

    static V butterfly(V x) {
        const V s1 = _mm256_setr_pd(1,-1, 1,-1);
        const V s2 = _mm256_setr_pd(1, 1,-1,-1);
        x = _mm256_fmadd_pd(x, s1, _mm256_permute4x64_pd(x, 0xb1));
        return _mm256_fmadd_pd(x, s2, _mm256_permute4x64_pd(x, 0x4e));
    }
};

template<class T, bool sign_input, bool sign_output>
void transform(T* row, std::size_t dimension, std::size_t n, T scale,
               const T* signs) noexcept {
    using P = Pack<T>;
    using V = typename P::V;
    constexpr auto width = P::width;
    const V factor = P::broadcast(scale);

    for (std::size_t base = 0; base < dimension; base += n) {
        T* x = row + base;
        const auto start = [&](std::size_t i) {
            V value = P::load(x + i);
            if constexpr (sign_input) {
                value = P::mul(value, P::load(signs + base + i));
            }
            return P::butterfly(value);
        };
        const auto finish = [&](std::size_t i, V value) {
            value = P::mul(value, factor);
            if constexpr (sign_output) {
                value = P::mul(value, P::load(signs + base + i));
            }
            P::store(x + i, value);
        };

        if (n == width) {
            finish(0, start(0));
            continue;
        }

        std::size_t stride = width;
        if (n >= 8 * width) {
            // Four independent register transforms, then two cross-vector
            // stages while their results are still in registers.
            for (std::size_t i = 0; i < n; i += 4 * width) {
                const V a = start(i);
                const V b = start(i + width);
                const V c = start(i + 2 * width);
                const V d = start(i + 3 * width);
                const V ab_sum = P::add(a, b);
                const V cd_sum = P::add(c, d);
                const V ab_diff = P::sub(a, b);
                const V cd_diff = P::sub(c, d);
                P::store(x + i, P::add(ab_sum, cd_sum));
                P::store(x + i + width, P::add(ab_diff, cd_diff));
                P::store(x + i + 2 * width, P::sub(ab_sum, cd_sum));
                P::store(x + i + 3 * width, P::sub(ab_diff, cd_diff));
            }
            stride *= 4;
        } else {
            for (std::size_t i = 0; i < n; i += width) {
                P::store(x + i, start(i));
            }
        }

        for (; stride < n / 2; stride *= 2) {
            for (std::size_t j = 0; j < n; j += 2 * stride) {
                for (std::size_t k = j; k < j + stride; k += width) {
                    const V a = P::load(x + k);
                    const V b = P::load(x + k + stride);
                    P::store(x + k, P::add(a, b));
                    P::store(x + k + stride, P::sub(a, b));
                }
            }
        }

        // Fold normalization and inverse signs into the last stores.
        for (std::size_t k = 0; k < n / 2; k += width) {
            const V a = P::load(x + k);
            const V b = P::load(x + k + n / 2);
            finish(k, P::add(a, b));
            finish(k + n / 2, P::sub(a, b));
        }
    }
}

} // namespace

template<class T>
void avx2(T* row, std::size_t dimension, std::size_t block_size, T scale,
          const T* signs, bool inverse) noexcept {
    if (block_size < Pack<T>::width) {
        scalar(row, dimension, block_size, scale, signs, inverse);
    } else if (!signs) {
        transform<T, false, false>(row, dimension, block_size, scale, signs);
    } else if (inverse) {
        transform<T, false, true>(row, dimension, block_size, scale, signs);
    } else {
        transform<T, true, false>(row, dimension, block_size, scale, signs);
    }
}

template void avx2(float*, std::size_t, std::size_t, float, const float*, bool) noexcept;
template void avx2(double*, std::size_t, std::size_t, double, const double*, bool) noexcept;

} // namespace qhr::detail
