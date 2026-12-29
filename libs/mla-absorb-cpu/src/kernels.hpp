// SPDX-License-Identifier: MIT
#pragma once

#include <mla/float16.hpp>
#include <mla/mla.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mla::detail {

namespace {

using std::size_t;

struct Scalar {
    static float dot(const float* x, const float* y, size_t n) noexcept {
        float sum = 0.0f;
        for (size_t i = 0; i < n; ++i) sum += x[i] * y[i];
        return sum;
    }

    // Either dst = a * src + dst, or dst = a * dst + src on a new maximum.
    template<bool rescale>
    static void update(float* dst, const float* src, float a, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = rescale ? a * dst[i] + src[i] : a * src[i] + dst[i];
        }
    }

    template<CacheType type>
    static void widen(const std::byte* src, float* dst, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            std::uint16_t bits;
            std::memcpy(&bits, src + 2 * i, sizeof(bits));
            dst[i] = type == CacheType::FP16 ? fp16_to_float(bits) : bf16_to_float(bits);
        }
    }
};

template<class Ops>
void read_row(const Inputs& in, const std::byte* cache, size_t t, size_t n, float* dst) noexcept {
    const size_t offset = t * n;
    switch (in.cache_type) {
    case CacheType::FP32:
        std::memcpy(dst, cache + offset * sizeof(float), n * sizeof(float));
        break;
    case CacheType::FP16:
        Ops::template widen<CacheType::FP16>(cache + offset * 2, dst, n);
        break;
    case CacheType::BF16:
        Ops::template widen<CacheType::BF16>(cache + offset * 2, dst, n);
        break;
    }
}

template<class Ops>
void project(const float* weights, const float* x, size_t rows, size_t cols, float* y) noexcept {
    for (size_t i = 0; i < rows; ++i) {
        y[i] = Ops::dot(weights + i * cols, x, cols);
    }
}

// sum and acc use the same running maximum. Only one exponential is
// needed per score, even when the old contributions must be rescaled.
template<class Ops>
void attend(float score, const float* value, size_t n, float& maximum,
            float& sum, float* acc) noexcept {
    if (score > maximum) {
        const float a = std::exp(maximum - score);
        maximum = score;
        sum = a * sum + 1.0f;
        Ops::template update<true>(acc, value, a, n);
    } else {
        const float a = std::exp(score - maximum);
        sum += a;
        Ops::template update<false>(acc, value, a, n);
    }
}

inline void normalize(float* x, size_t n, float sum) noexcept {
    const float inverse = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) x[i] *= inverse;
}

template<class Ops>
void absorbed(const Shape& s, const Inputs& in, float* output, float* work, float scale) noexcept {
    const auto [heads, c, r, k, v, tokens] = s;
    float* latent = work;
    float* rope = latent + c;
    float* query = rope + r;
    float* acc = query + heads * c;
    float* maximum = acc + heads * c;
    float* sum = maximum + heads;

    std::fill_n(query, heads * c, 0.0f);
    std::fill_n(acc, heads * c, 0.0f);
    std::fill_n(maximum, heads, -std::numeric_limits<float>::infinity());
    std::fill_n(sum, heads, 0.0f);

    // Stream rows of W_uk, accumulating W_uk^T q without a transpose buffer.
    for (size_t h = 0; h < heads; ++h) {
        for (size_t i = h * k; i < (h + 1) * k; ++i) {
            Ops::template update<false>(query + h * c, in.w_uk.data() + i * c,
                                        in.q_nope[i], c);
        }
    }

    // Token-major traversal shares each cache row across all heads.
    for (size_t t = 0; t < tokens; ++t) {
        read_row<Ops>(in, in.c_kv.data(), t, c, latent);
        read_row<Ops>(in, in.k_pe.data(), t, r, rope);
        for (size_t h = 0; h < heads; ++h) {
            const float score = Ops::dot(query + h * c, latent, c)
                              + Ops::dot(in.q_pe.data() + h * r, rope, r);
            attend<Ops>(score * scale, latent, c, maximum[h], sum[h], acc + h * c);
        }
    }

    for (size_t h = 0; h < heads; ++h) {
        normalize(acc + h * c, c, sum[h]);
        project<Ops>(in.w_uv.data() + h * v * c, acc + h * c, v, c, output + h * v);
    }
}

template<class Ops>
void explicit_mla(const Shape& s, const Inputs& in, float* output, float* work, float scale) noexcept {
    const auto [heads, c, r, k, v, tokens] = s;
    float* latent = work;
    float* rope = latent + c;
    float* key = rope + r;
    float* value = key + k;

    // Keep one head's two projection matrices hot across the sequence.
    for (size_t h = 0; h < heads; ++h) {
        float maximum = -std::numeric_limits<float>::infinity();
        float sum = 0.0f;
        float* acc = output + h * v;
        std::fill_n(acc, v, 0.0f);
        for (size_t t = 0; t < tokens; ++t) {
            read_row<Ops>(in, in.c_kv.data(), t, c, latent);
            read_row<Ops>(in, in.k_pe.data(), t, r, rope);
            project<Ops>(in.w_uk.data() + h * k * c, latent, k, c, key);
            project<Ops>(in.w_uv.data() + h * v * c, latent, v, c, value);
            const float score = Ops::dot(in.q_nope.data() + h * k, key, k)
                              + Ops::dot(in.q_pe.data() + h * r, rope, r);
            attend<Ops>(score * scale, value, v, maximum, sum, acc);
        }
        normalize(acc, v, sum);
    }
}

} // namespace

#ifdef MLA_WITH_AVX2
void run_avx2(const Shape&, const Inputs&, float*, float*, float, bool) noexcept;
#endif

} // namespace mla::detail
