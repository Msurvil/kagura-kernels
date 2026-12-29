#include "kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(_MSC_VER)
#define LUT_INLINE __forceinline
#else
#define LUT_INLINE inline __attribute__((always_inline))
#endif

namespace xmm_lut::detail {
namespace {

LUT_INLINE __m128i direct_pair(const Entry& lo, const Entry& hi) noexcept {
    const auto half = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&lo));
    return _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(half), &hi.payload));
}

LUT_INLINE __m128i gpr_pair(std::uint64_t lo, std::uint64_t hi) noexcept {
    const auto a = _mm_cvtsi64_si128(std::bit_cast<long long>(lo));
    const auto b = _mm_cvtsi64_si128(std::bit_cast<long long>(hi));
    return _mm_unpacklo_epi64(a, b);
}

template<bool Direct>
LUT_INLINE __m256i gather(const Entry& e0, const Entry& e1,
                          const Entry& e2, const Entry& e3) noexcept {
    if constexpr (Direct) {
        const auto lo = direct_pair(e0, e1);
        const auto hi = direct_pair(e2, e3);
        return _mm256_set_m128i(hi, lo);
    } else {
        auto a = std::bit_cast<std::uint64_t>(e0.payload);
        auto b = std::bit_cast<std::uint64_t>(e1.payload);
        auto c = std::bit_cast<std::uint64_t>(e2.payload);
        auto d = std::bit_cast<std::uint64_t>(e3.payload);
#if defined(__GNUC__) || defined(__clang__)
        // Register constraints keep the optimizer from folding the scalar
        // loads back into the vector operations. Emits no instructions.
        __asm__("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
#endif
        const auto lo = gpr_pair(a, b);
        const auto hi = gpr_pair(c, d);
        return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    }
}

LUT_INLINE __m256i dot(__m256i acc, __m256i x, __m256i w) noexcept {
#if defined(XMM_LUT_VNNI)
    return _mm256_dpbusd_avx_epi32(acc, x, w);
#else
    // Each pair lies in [-510,510], so the saturating step is exact.
    const auto pairs = _mm256_maddubs_epi16(x, w);
    const auto groups = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    return _mm256_add_epi32(acc, groups);
#endif
}

LUT_INLINE std::int32_t reduce(__m256i v) noexcept {
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

template<bool Direct, std::size_t N, std::size_t M, class Word>
LUT_INLINE void accumulate(__m256i (&acc)[M], Word keys, const Q8* x,
                           std::size_t stride, std::size_t offset) noexcept {
    constexpr auto bits = PackedBlock<N>::bits;
    constexpr auto mask = N - 1;
    const auto* t = codebook<N>().entries;
    const auto w = gather<Direct>(t[keys & mask], t[(keys >> bits) & mask],
                                  t[(keys >> (2 * bits)) & mask], t[(keys >> (3 * bits)) & mask]);
    for (std::size_t m = 0; m < M; ++m) {
        const auto* p = x[m * stride].values.data() + offset;
        acc[m] = dot(acc[m], _mm256_load_si256(reinterpret_cast<const __m256i*>(p)), w);
    }
}

template<class Word>
LUT_INLINE Word read(const std::uint8_t* p) noexcept {
    Word word;
    std::memcpy(&word, p, sizeof(word));
    return word;
}

template<bool Direct, std::size_t N, std::size_t M>
void run(const Job<N>& job) noexcept {
    const auto blocks = job.shape.blocks_per_row;
    for (std::size_t row = 0; row < job.shape.rows; ++row) {
        __m256i acc[M]{};
        for (std::size_t k = 0; k < blocks; ++k) {
            const auto* w = job.weights[row * blocks + k].bytes.data();
            const auto* x = job.activations + k;
            if constexpr (N == 256) {
                for (unsigned g = 0; g < 8; ++g)
                    accumulate<Direct, N>(acc, read<std::uint32_t>(w + 4 * g), x, blocks, 32 * g);
            } else {
                // Eight 11-bit keys fit in 11 bytes. Overlapping reads at
                // byte 0 and 3 cover both halves without touching byte 11.
                for (unsigned g = 0; g < 4; ++g) {
                    const auto* p = w + 11 * g;
                    accumulate<Direct, N>(acc, read<std::uint64_t>(p), x, blocks, 64 * g);
                    accumulate<Direct, N>(acc, read<std::uint64_t>(p + 3) >> 20,
                                          x, blocks, 64 * g + 32);
                }
            }
        }
        for (std::size_t m = 0; m < M; ++m) {
            const auto sum = reduce(acc[m]);
            job.output[row * M + m] = {sum, static_cast<float>(sum) * job.scale};
        }
    }
}

template<bool Direct, std::size_t N>
void by_tokens(const Job<N>& job) noexcept {
    switch (job.shape.tokens) {
        case 1: return run<Direct, N, 1>(job);
        case 2: return run<Direct, N, 2>(job);
        case 3: return run<Direct, N, 3>(job);
        case 4: return run<Direct, N, 4>(job);
        case 5: return run<Direct, N, 5>(job);
        case 6: return run<Direct, N, 6>(job);
        case 7: return run<Direct, N, 7>(job);
        case 8: return run<Direct, N, 8>(job);
    }
}

} // namespace

#if defined(XMM_LUT_VNNI)
#define LUT_KERNEL avx_vnni
#else
#define LUT_KERNEL avx2
#endif

template<std::size_t N>
void LUT_KERNEL(const Job<N>& job, Backend backend) noexcept {
    if (backend == Backend::gpr) return by_tokens<false>(job);
    return by_tokens<true>(job);
}

template void LUT_KERNEL(const Job<256>&, Backend) noexcept;
template void LUT_KERNEL(const Job<2048>&, Backend) noexcept;

} // namespace xmm_lut::detail
