#include "validate.hpp"
#include "vector_math.hpp"

namespace swiglu_q8 {
namespace {

inline __m256 magnitude(__m256 x) noexcept {
    return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
}

inline __m128 absmax(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    const auto ab = _mm256_max_ps(magnitude(a), magnitude(b));
    const auto cd = _mm256_max_ps(magnitude(c), magnitude(d));
    const auto peak = _mm256_max_ps(ab, cd);
    auto v = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_max_ss(v, _mm_shuffle_ps(v, v, 1));
}

inline void quantize(__m256 a, __m256 b, __m256 c, __m256 d, Block& block) noexcept {
    const auto peak = absmax(a, b, c, d);
    const auto scale = _mm_div_ss(peak, _mm_set_ss(127.0f));
    // A nonzero subnormal peak can give a zero scale. Force at least one
    // FP32 unit in the last place at zero, leaving all-zero blocks intact.
    const auto nonzero = _mm_cmpgt_ss(peak, _mm_setzero_ps());
    const auto floor_bits = _mm_and_si128(_mm_castps_si128(nonzero), _mm_set1_epi32(1));
    const auto step = _mm_castsi128_ps(_mm_max_epi32(_mm_castps_si128(scale), floor_bits));
    _mm_store_ss(&block.d, step);
    const auto divisor = _mm256_broadcastss_ps(_mm_blendv_ps(_mm_set_ss(1.0f), step, nonzero));

    const auto qa = _mm256_cvtps_epi32(_mm256_div_ps(a, divisor));
    const auto qb = _mm256_cvtps_epi32(_mm256_div_ps(b, divisor));
    const auto qc = _mm256_cvtps_epi32(_mm256_div_ps(c, divisor));
    const auto qd = _mm256_cvtps_epi32(_mm256_div_ps(d, divisor));
    const auto bytes = _mm256_packs_epi16(_mm256_packs_epi32(qa, qb), _mm256_packs_epi32(qc, qd));
    // Both narrowing operations work independently within 128-bit lanes.
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const auto qs = _mm256_permutevar8x32_epi32(_mm256_max_epi8(bytes, _mm256_set1_epi8(-127)), order);
    const auto uq = _mm256_xor_si256(qs, _mm256_set1_epi8(-128));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(block.qs), qs);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(block.uq), uq);

    // SAD counts two groups of eight in each half. Undo the unsigned bias.
    const auto groups = _mm256_sad_epu8(uq, _mm256_setzero_si256());
    const auto halves = _mm256_add_epi32(groups, _mm256_srli_si256(groups, 8));
    const auto sums = _mm256_sub_epi32(halves, _mm256_set1_epi32(16 * 128));
    block.bsums[0] = static_cast<std::int16_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(sums)));
    block.bsums[1] = static_cast<std::int16_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(sums, 1)));
}

// Keep the compiler from hoisting the entire polynomial into the caller's
// loop. The empty constraints below keep completed lanes live in registers
// and limit scheduling of later loads. They emit no machine instructions.
template<bool Bf16>
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void fused_block(const float* gate, const float* up, Block& out) noexcept {
    auto a = detail::activate8(gate, up);
#if defined(__GNUC__) && !defined(_MSC_VER)
    __asm__ volatile("" : "+x"(a) : : "memory");
#endif
    auto b = detail::activate8(gate + 8, up + 8);
#if defined(__GNUC__) && !defined(_MSC_VER)
    __asm__ volatile("" : "+x"(a), "+x"(b) : : "memory");
#endif
    auto c = detail::activate8(gate + 16, up + 16);
#if defined(__GNUC__) && !defined(_MSC_VER)
    __asm__ volatile("" : "+x"(a), "+x"(b), "+x"(c) : : "memory");
#endif
    auto d = detail::activate8(gate + 24, up + 24);
#if defined(__GNUC__) && !defined(_MSC_VER)
    __asm__ volatile("" : "+x"(a), "+x"(b), "+x"(c), "+x"(d) : : "memory");
#endif
    quantize(detail::apply_precision<Bf16>(a), detail::apply_precision<Bf16>(b),
             detail::apply_precision<Bf16>(c), detail::apply_precision<Bf16>(d), out);
}

template<bool Bf16>
void fused_blocks(const float* gate, const float* up, Block* output, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; i += block_size) {
        fused_block<Bf16>(gate + i, up + i, output[i / block_size]);
    }
}

template<bool Bf16>
void materialize(const float* gate, const float* up, float* tmp, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; i += 8) {
        _mm256_storeu_ps(tmp + i, detail::apply_precision<Bf16>(detail::activate8(gate + i, up + i)));
    }
}

} // namespace

bool fused(Batch batch, std::span<Block> output, Precision precision) noexcept {
    if (!detail::valid(batch, output, precision)) {
        return false;
    }
    const auto kernel = precision == Precision::bf16 ? fused_blocks<true> : fused_blocks<false>;
    kernel(batch.gate.data(), batch.up.data(), output.data(), batch.rows * batch.width);
    return true;
}

bool unfused(Batch batch, std::span<Block> output, std::span<float> scratch,
             Precision precision) noexcept {
    if (!detail::valid(batch, output, precision, &scratch)) {
        return false;
    }
    const auto count = batch.rows * batch.width;
    const auto pass = precision == Precision::bf16 ? materialize<true> : materialize<false>;
    pass(batch.gate.data(), batch.up.data(), scratch.data(), count);
    for (std::size_t i = 0; i < count; i += block_size) {
        const auto* p = scratch.data() + i;
        quantize(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8),
                 _mm256_loadu_ps(p + 16), _mm256_loadu_ps(p + 24), output[i / block_size]);
    }
    return true;
}

} // namespace swiglu_q8
