#include "detail.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <immintrin.h>

namespace opt8bit::detail {
namespace {

__m256 load_weights(const float* w) noexcept {
    return _mm256_loadu_ps(w);
}

__m256 load_weights(const BFloat16* w) noexcept {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
}

__m128i pack_words(__m256i integers) noexcept {
    return _mm_packus_epi32(_mm256_castsi256_si128(integers),
                           _mm256_extracti128_si256(integers, 1));
}

void store_weights(float* w, __m256 value, const Job&, std::size_t) noexcept {
    _mm256_storeu_ps(w, value);
}

__m256i broadcast(std::uint32_t bits) noexcept {
    return _mm256_set1_epi32(std::bit_cast<std::int32_t>(bits));
}

// Mix the absolute lane counter with the step key using wrapping integer arithmetic.
__m256i noise(std::uint64_t key, std::uint64_t index) noexcept {
    const auto lo = static_cast<std::uint32_t>(index);
    const auto hi = static_cast<std::uint32_t>(index >> 32);
    auto x = _mm256_add_epi32(broadcast(lo), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    x = _mm256_xor_si256(x, broadcast(static_cast<std::uint32_t>(key)));
    x = _mm256_mullo_epi32(_mm256_xor_si256(x, _mm256_srli_epi32(x, 16)), broadcast(0x739ab4c5u));
    x = _mm256_add_epi32(x, broadcast(static_cast<std::uint32_t>(key >> 32) + hi * 0xc8d31f95u));
    x = _mm256_mullo_epi32(_mm256_xor_si256(x, _mm256_srli_epi32(x, 13)), broadcast(0xc29f61bdu));
    return _mm256_srli_epi32(x, 16);
}

void store_weights(BFloat16* w, __m256 value, const Job& job, std::size_t index) noexcept {
    const auto bits = _mm256_castps_si256(value);
    const auto odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), broadcast(1));
    const auto bias = job.rounding == Rounding::stochastic ? noise(job.random_key, index)
                        : _mm256_add_epi32(broadcast(0x7fffu), odd);
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(w), pack_words(rounded));
}

__m256 decode(const std::uint8_t* codes, const Codebook& book, __m256 scale) noexcept {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes));
    const auto indices = _mm256_cvtepu8_epi32(bytes);
    return _mm256_mul_ps(scale, _mm256_i32gather_ps(book.values().data(), indices, 4));
}

// Index by sign, exponent and the first six mantissa bits. Each bin spans
// at most one midpoint (verified against both tables in the quantization test).
// Thus one candidate lookup and one exact FP32 comparison suffice per lane.
struct Search {
    static constexpr int shift = 17;
    static constexpr int first = std::bit_cast<std::uint32_t>(0x1p-56f) >> shift;
    static constexpr int last = std::bit_cast<std::uint32_t>(1.0f) >> shift;
    static constexpr int bins = last - first + 1;
    std::array<int, 2 * bins> candidate{};

    explicit Search(const Codebook& book) noexcept {
        for (int i = 0; i < bins; ++i) {
            const auto raw = static_cast<std::uint32_t>(i + first) << shift;
            const float positive = std::bit_cast<float>(raw);
            const float negative = std::bit_cast<float>(raw | 0x8001ffffu);
            candidate[i] = std::min(255, 1 + book.encode(positive));
            candidate[i + bins] = std::min(255, 1 + book.encode(negative));
        }
    }
};

__m256i encode(__m256 x, const Codebook& book, const Search& lookup) noexcept {
    const auto bits = _mm256_castps_si256(x);
    const auto prefix = _mm256_and_si256(_mm256_srli_epi32(bits, Search::shift), broadcast(0x3fffu));
    const auto bounded = _mm256_min_epi32(_mm256_max_epi32(prefix, broadcast(Search::first)),
                                          broadcast(Search::last));
    const auto sign = _mm256_and_si256(_mm256_srai_epi32(bits, 31), broadcast(Search::bins));
    const auto bin = _mm256_add_epi32(sign, _mm256_sub_epi32(bounded, broadcast(Search::first)));
    const auto index = _mm256_i32gather_epi32(lookup.candidate.data(), bin, 4);
    const auto edge = _mm256_i32gather_ps(book.lower_bounds().data(), index, 4);
    // A true comparison is all ones, i.e. -1.
    return _mm256_add_epi32(index, _mm256_castps_si256(_mm256_cmp_ps(x, edge, _CMP_LT_OQ)));
}

float maximum(__m256 vector) noexcept {
    auto half = _mm_max_ps(_mm256_castps256_ps128(vector), _mm256_extractf128_ps(vector, 1));
    half = _mm_max_ps(half, _mm_movehl_ps(half, half));
    half = _mm_max_ss(half, _mm_shuffle_ps(half, half, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(half);
}

template<Moment Kind>
void quantize(const float* values, __m256 maxima, const Codebook& book,
              std::uint8_t* codes, float& scale) noexcept {
    scale = maximum(maxima);
    if (scale == 0) {
        std::fill_n(codes, block_size, book.zero());
        return;
    }
    static const Search lookup(book);
    const auto divisor = _mm256_set1_ps(scale);
    for (std::size_t i = 0; i < block_size; i += 8) {
        const auto x = _mm256_div_ps(_mm256_load_ps(values + i), divisor);
        const auto words = pack_words(encode(x, book, lookup));
        const auto bytes = _mm_packus_epi16(words, words);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(codes + i), bytes);
    }
}

struct Block {
    std::uint8_t* m;
    std::uint8_t* v;
    float* m_scale;
    float* v_scale;
};

template<bool Adam, class Weight>
void update_block(const Job& job, Weight* weights, const float* gradients,
                  Block block, std::size_t offset) noexcept {
    const auto& m_book = codebook(Moment::momentum);
    const auto& v_book = codebook(Moment::variance);
    const auto& p = job.params;
    const auto& f = job.factors;
    const auto b1 = _mm256_set1_ps(p.beta1), b2 = _mm256_set1_ps(p.beta2);
    const auto c1 = _mm256_set1_ps(1 - p.beta1), c2 = _mm256_set1_ps(1 - p.beta2);
    const auto zero = _mm256_setzero_ps();
    const auto m_scale = _mm256_set1_ps(*block.m_scale);
    const auto v_scale = Adam ? _mm256_set1_ps(*block.v_scale) : zero;
    auto m_max = zero, v_max = zero;
    alignas(32) float next_m[block_size];
    alignas(32) float next_v[Adam ? block_size : 1];

    // Use the new FP32 moments for the weight update before encoding this block.
    for (std::size_t i = 0; i < block_size; i += 8) {
        const auto g = _mm256_mul_ps(_mm256_loadu_ps(gradients + i), _mm256_set1_ps(f.clip));
        const auto old_m = decode(block.m + i, m_book, m_scale);
        const auto blend = _mm256_fmadd_ps(b1, old_m, _mm256_mul_ps(c1, g));
        __m256 direction, m;
        if constexpr (Adam) {
            m = blend;
            const auto old_v = decode(block.v + i, v_book, v_scale);
            const auto v = _mm256_fmadd_ps(b2, old_v, _mm256_mul_ps(c2, _mm256_mul_ps(g, g)));
            _mm256_store_ps(next_v + i, v);
            v_max = _mm256_max_ps(v_max, v);
            const auto v_hat = _mm256_mul_ps(v, _mm256_set1_ps(f.correction2));
            const auto denom = _mm256_add_ps(_mm256_sqrt_ps(v_hat), _mm256_set1_ps(p.epsilon));
            direction = _mm256_div_ps(_mm256_mul_ps(m, _mm256_set1_ps(f.correction1)), denom);
        } else {
            const auto positive = _mm256_cmp_ps(blend, zero, _CMP_GT_OQ);
            const auto negative = _mm256_cmp_ps(blend, zero, _CMP_LT_OQ);
            direction = _mm256_or_ps(_mm256_and_ps(positive, _mm256_set1_ps(1.0f)),
                                     _mm256_and_ps(negative, _mm256_set1_ps(-1.0f)));
            m = _mm256_fmadd_ps(b2, old_m, _mm256_mul_ps(c2, g));
        }
        _mm256_store_ps(next_m + i, m);
        m_max = _mm256_max_ps(m_max, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), m));
        const auto w = _mm256_mul_ps(load_weights(weights + i), _mm256_set1_ps(f.decay));
        const auto updated = _mm256_fnmadd_ps(_mm256_set1_ps(f.lr), direction, w);
        store_weights(weights + i, updated, job, offset + i);
    }
    quantize<Moment::momentum>(next_m, m_max, m_book, block.m, *block.m_scale);
    if constexpr (Adam) {
        quantize<Moment::variance>(next_v, v_max, v_book, block.v, *block.v_scale);
    }
}

// Only the final partial block needs padding. Zero lanes leave both maxima unchanged.
template<bool Adam, class Weight>
void update_tail(const Job& job, Weight* weights, Block block, std::size_t offset) noexcept {
    const auto n = job.size - offset;
    std::array<Weight, block_size> w{};
    std::array<float, block_size> g{};
    std::array<std::uint8_t, block_size> m, v{};
    m.fill(codebook(Moment::momentum).zero());
    std::copy_n(weights, n, w.data());
    std::copy_n(job.gradients + offset, n, g.data());
    std::copy_n(block.m, n, m.data());
    if constexpr (Adam) {
        std::copy_n(block.v, n, v.data());
    }
    update_block<Adam>(job, w.data(), g.data(),
                       {m.data(), v.data(), block.m_scale, block.v_scale}, offset);
    std::copy_n(w.data(), n, weights);
    std::copy_n(m.data(), n, block.m);
    if constexpr (Adam) {
        std::copy_n(v.data(), n, block.v);
    }
}

template<bool Adam, class Weight>
void update_range(const Job& job, void* data, std::size_t first, std::size_t last) noexcept {
    for (auto b = first; b < last; ++b) {
        const auto offset = b * block_size;
        auto* weights = static_cast<Weight*>(data) + offset;
        Block block{job.m.codes + offset, Adam ? job.v.codes + offset : nullptr,
                    job.m.scales + b, Adam ? job.v.scales + b : nullptr};
        if (job.size - offset >= block_size) {
            update_block<Adam>(job, weights, job.gradients + offset, block, offset);
        } else {
            update_tail<Adam>(job, weights, block, offset);
        }
    }
}

} // namespace

Kernel kernel(Algorithm algorithm, bool bf16) noexcept {
    if (algorithm == Algorithm::adamw) {
        return bf16 ? update_range<true, BFloat16> : update_range<true, float>;
    }
    return bf16 ? update_range<false, BFloat16> : update_range<false, float>;
}

} // namespace opt8bit::detail
