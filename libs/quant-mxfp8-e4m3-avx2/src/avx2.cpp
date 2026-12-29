#include "batch.hpp"

#include <algorithm>
#include <immintrin.h>
#include <type_traits>

namespace mxfp8::avx2 {
namespace {

inline __m256i lanes(int x) noexcept {
    return _mm256_set1_epi32(x);
}

inline __m256i load_bits(const float* p) noexcept {
    return _mm256_castps_si256(_mm256_loadu_ps(p));
}

inline __m256i finite_magnitudes(__m256i bits) noexcept {
    const auto mag = _mm256_and_si256(bits, lanes(0x7fffffff));
    return _mm256_and_si256(mag, _mm256_cmpgt_epi32(lanes(0x7f800000), mag));
}

std::uint8_t choose_scale(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const auto ab = _mm256_max_epi32(finite_magnitudes(a), finite_magnitudes(b));
    const auto cd = _mm256_max_epi32(finite_magnitudes(c), finite_magnitudes(d));
    const auto v = _mm256_max_epi32(ab, cd);
    auto m = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    const int peak = _mm_cvtsi128_si32(m);
    if (peak == 0) {
        return unit_scale;
    }
    // 448 = 1.75 * 2^8. Carry into the next exponent iff the
    // significand exceeds 1.75, including by just one binary32 ulp.
    return static_cast<std::uint8_t>(std::max(0, ((peak + 0x1fffff) >> 23) - 8));
}

inline __m256i encode8(__m256i bits, int scale) noexcept {
    const auto one = lanes(1);
    const auto mag = _mm256_and_si256(bits, lanes(0x7fffffff));
    auto exp = _mm256_srli_epi32(mag, 23);
    auto frac = _mm256_and_si256(mag, lanes(0x7fffff));
    // Only scales below 11 can round a binary32 subnormal away from zero.
    // Its fraction is an integer times 2^-149. Converting that integer
    // is exact and also works with denormals-are-zero enabled.
    if (scale < 11) {
        const auto denorm = _mm256_cmpeq_epi32(exp, lanes(0));
        const auto norm = _mm256_castps_si256(_mm256_cvtepi32_ps(frac));
        const auto adjusted = _mm256_sub_epi32(_mm256_srli_epi32(norm, 23), lanes(149));
        exp = _mm256_blendv_epi8(exp, adjusted, denorm);
        frac = _mm256_blendv_epi8(frac, _mm256_and_si256(norm, lanes(0x7fffff)), denorm);
    }

    // k is the target biased exponent minus one. Below the normal range
    // shift the significand farther before the single rounding step.
    const auto k = _mm256_add_epi32(exp, lanes(6 - scale));
    const auto shift = _mm256_sub_epi32(lanes(20), _mm256_min_epi32(k, lanes(0)));
    const auto sig = _mm256_or_si256(frac, lanes(0x800000));
    const auto odd = _mm256_and_si256(_mm256_srlv_epi32(sig, shift), one);
    const auto half = _mm256_sllv_epi32(one, _mm256_sub_epi32(shift, one));
    const auto bias = _mm256_add_epi32(_mm256_sub_epi32(half, one), odd);
    // Variable shifts of 32 or more yield zero in AVX2.
    const auto rounded = _mm256_srlv_epi32(_mm256_add_epi32(sig, bias), shift);
    const auto base = _mm256_slli_epi32(_mm256_max_epi32(k, lanes(0)), 3);
    auto code = _mm256_min_epi32(lanes(126), _mm256_add_epi32(base, rounded));

    const auto nan = _mm256_cmpgt_epi32(mag, lanes(0x7f800000));
    const auto special = _mm256_cmpgt_epi32(mag, lanes(0x7f7fffff));
    code = _mm256_blendv_epi8(code, _mm256_sub_epi32(lanes(126), nan), special);
    const auto sign = _mm256_and_si256(_mm256_srli_epi32(bits, 24), lanes(0x80));
    return _mm256_or_si256(sign, code);
}

Block pack(__m256i a, __m256i b, __m256i c, __m256i d, std::uint8_t scale) noexcept {
    Block block;
    block.scale = scale;
    if (scale == nan_scale) {
        block.codes.fill(0x7f);
        return block;
    }
    const auto ab = _mm256_packus_epi32(encode8(a, scale), encode8(b, scale));
    const auto cd = _mm256_packus_epi32(encode8(c, scale), encode8(d, scale));
    // Packing is local to the 128-bit halves. Interleave the halves again.
    const auto bytes = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(ab, cd),
                                                   _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(block.codes.data()), bytes);
    return block;
}

inline __m256 decode8(const std::uint8_t* p, int scale) noexcept {
    const auto nan = lanes(0x7fc00000);
    if (scale == nan_scale) {
        return _mm256_castsi256_ps(nan);
    }
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const auto codes = _mm256_cvtepu8_epi32(bytes);
    const auto mag = _mm256_and_si256(codes, lanes(127));
    const auto sign = _mm256_slli_epi32(_mm256_and_si256(codes, lanes(128)), 24);

    // Normal codes already contain the leading bits of an FP32 encoding.
    // For subnormals use the exact integer magnitude times 2^-9 instead.
    const auto normal = _mm256_add_epi32(_mm256_slli_epi32(mag, 20), lanes((scale - 7) * 0x800000));
    const auto sub = _mm256_add_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(mag)),
                                      lanes((scale - 136) * 0x800000));
    auto result = _mm256_blendv_epi8(normal, sub, _mm256_cmpgt_epi32(lanes(8), mag));
    if (scale < 10) {
        // The tentative biased exponent can be nonpositive. Reposition
        // the leading bit explicitly to produce exact binary32 subnormals.
        const auto e = _mm256_srai_epi32(result, 23);
        const auto sig = _mm256_or_si256(_mm256_and_si256(result, lanes(0x7fffff)), lanes(0x800000));
        const auto tiny = _mm256_srlv_epi32(sig, _mm256_sub_epi32(lanes(1), e));
        result = _mm256_blendv_epi8(tiny, result, _mm256_cmpgt_epi32(e, lanes(0)));
    } else if (scale > 246) {
        result = _mm256_min_epu32(result, lanes(0x7f7fffff));
    }
    result = _mm256_andnot_si256(_mm256_cmpeq_epi32(mag, lanes(0)), result);
    result = _mm256_blendv_epi8(result, nan, _mm256_cmpeq_epi32(mag, lanes(127)));
    return _mm256_castsi256_ps(_mm256_or_si256(sign, result));
}

inline float reduce_sum(__m256 x) noexcept {
    auto t = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55)));
}

template<class T>
float dot_product(std::span<const Block> lhs, std::span<const T> rhs) noexcept {
    __m256 sums[4]{};
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const auto& a = lhs[i];
        for (std::size_t j = 0; j < 4; ++j) {
            const auto x = decode8(a.codes.data() + j * 8, a.scale);
            __m256 y;
            if constexpr (std::is_same_v<T, float>) {
                y = _mm256_loadu_ps(rhs.data() + i * block_size + j * 8);
            } else {
                y = decode8(rhs[i].codes.data() + j * 8, rhs[i].scale);
            }
            sums[j] = _mm256_fmadd_ps(x, y, sums[j]);
        }
    }
    const auto lo = _mm256_add_ps(sums[0], sums[1]);
    const auto hi = _mm256_add_ps(sums[2], sums[3]);
    return reduce_sum(_mm256_add_ps(lo, hi));
}
} // namespace

Block encode_block(InputBlock input) noexcept {
    const auto a = load_bits(input.data());
    const auto b = load_bits(input.data() + 8);
    const auto c = load_bits(input.data() + 16);
    const auto d = load_bits(input.data() + 24);
    return pack(a, b, c, d, choose_scale(a, b, c, d));
}

Block encode_block(InputBlock input, std::uint8_t scale) noexcept {
    return pack(load_bits(input.data()), load_bits(input.data() + 8),
                load_bits(input.data() + 16), load_bits(input.data() + 24), scale);
}

void decode_block(const Block& input, OutputBlock output) noexcept {
    for (std::size_t i = 0; i < block_size; i += 8) {
        _mm256_storeu_ps(output.data() + i, decode8(input.codes.data() + i, input.scale));
    }
}

bool encode(std::span<const float> input, std::span<Block> output) noexcept {
    return detail::encode<avx2::encode_block>(input, output);
}

bool decode(std::span<const Block> input, std::span<float> output) noexcept {
    return detail::decode<avx2::decode_block>(input, output);
}

std::optional<float> dot(std::span<const Block> lhs, std::span<const float> rhs) noexcept {
    if (!detail::matches(lhs.size(), rhs.size())) {
        return std::nullopt;
    }
    return dot_product(lhs, rhs);
}

std::optional<float> dot(std::span<const Block> lhs, std::span<const Block> rhs) noexcept {
    if (lhs.size() != rhs.size()) {
        return std::nullopt;
    }
    return dot_product(lhs, rhs);
}
} // namespace mxfp8::avx2
