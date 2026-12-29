#include "kernels.hpp"
#include "narrow_bf16.hpp"

namespace vnni::detail {
namespace {

inline __m256 load_bf16(const std::uint16_t* p) noexcept {
    const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

inline __m256 load_fp16(const std::uint16_t* p) noexcept {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

inline __m256 load_f32(const float* p) noexcept { return _mm256_loadu_ps(p); }

template<auto load, auto decode>
void widen(const std::uint16_t* src, float* dst, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; n - i >= 8; i += 8) {
        _mm256_storeu_ps(dst + i, load(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = decode(src[i]);
    }
}

void f32_to_fp16(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; n - i >= 8; i += 8) {
        const auto bits = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), bits);
    }
    for (; i < n; ++i) {
        dst[i] = encode_fp16(src[i]);
    }
}

void f32_to_bf16(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
    narrow_bf16(src, dst, n, [](__m256i biased, __m256i x) {
        const auto parity = _mm256_and_si256(_mm256_srli_epi32(x, 16), _mm256_set1_epi32(1));
        return _mm256_add_epi32(biased, parity);
    });
}

inline void add_output(float* out, __m256 sum) noexcept {
    const auto result = _mm256_add_ps(_mm256_loadu_ps(out), sum);
    const auto nan = _mm256_cmp_ps(result, result, _CMP_UNORD_Q);
    const auto quiet = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fc00000));
    _mm256_storeu_ps(out, _mm256_blendv_ps(result, quiet, nan));
}

template<auto load, class T>
void accumulate(Shape shape, const T* experts, const float* weights, float* out) noexcept {
    static_assert(hidden_size % 32 == 0);
    for (std::size_t m = 0; m < shape.rows; ++m) {
        // Four independent groups of channels, each with the same serial k order.
        for (std::size_t h = 0; h < hidden_size; h += 32) {
            auto a = _mm256_setzero_ps();
            auto b = _mm256_setzero_ps();
            auto c = _mm256_setzero_ps();
            auto d = _mm256_setzero_ps();
            for (std::size_t k = 0; k < shape.top_k; ++k) {
                const auto w = _mm256_set1_ps(weights[k]);
                const auto* p = experts + k * hidden_size + h;
                a = _mm256_add_ps(a, _mm256_mul_ps(w, load(p)));
                b = _mm256_add_ps(b, _mm256_mul_ps(w, load(p + 8)));
                c = _mm256_add_ps(c, _mm256_mul_ps(w, load(p + 16)));
                d = _mm256_add_ps(d, _mm256_mul_ps(w, load(p + 24)));
            }
            add_output(out + h, a);
            add_output(out + h + 8, b);
            add_output(out + h + 16, c);
            add_output(out + h + 24, d);
        }
        experts += shape.top_k * hidden_size;
        weights += shape.top_k;
        out += hidden_size;
    }
}

constexpr Kernels make_kernels(Convert<float, std::uint16_t> narrow) noexcept {
    return {widen<load_bf16, decode_bf16>, widen<load_fp16, decode_fp16>,
            narrow, f32_to_fp16, accumulate<load_bf16>, accumulate<load_fp16>, accumulate<load_f32>};
}

} // namespace

constinit const Kernels avx2 = make_kernels(f32_to_bf16);
constinit const Kernels avx_vnni = make_kernels(narrow_bf16_vnni);

} // namespace vnni::detail
