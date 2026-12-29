#include "avx2.hpp"
#include "validation.hpp"

#include <algorithm>

namespace draft_mla {
namespace {

std::size_t row_stride(const Config& c) noexcept {
    return (c.window + 7) & ~std::size_t{7};
}

std::size_t visible_tokens(const Config& c, std::size_t t) noexcept {
    const auto prefix = c.window - c.query_tokens;
    if (c.mask == Mask::causal) {
        return prefix + t + 1;
    }
    if (c.block_size == 0) {
        return c.window;
    }
    const auto remaining = c.block_size - t % c.block_size;
    return prefix + t + std::min(remaining, c.query_tokens - t);
}

// Each physical run maps to consecutive columns of the same softmax row.
template<class T>
struct Run {
    const T* keys;
    const T* values;
    std::size_t column;
    std::size_t length;

    Run slice(std::size_t begin, std::size_t end, std::size_t dim) const noexcept {
        const auto from = std::clamp(begin, column, column + length);
        const auto to = std::clamp(end, column, column + length);
        const auto skip = (from - column) * dim;
        return {keys + skip, values + skip, from, to - from};
    }
};

template<std::size_t Heads, class T>
void score_run(const float* q, Run<T> run, std::size_t dim, float scale,
               float* rows, std::size_t stride) noexcept {
    for (std::size_t token = 0; token < run.length; ++token) {
        const T* k = run.keys + token * dim;
        __m256 sums[Heads][4]{};
        std::size_t i = 0;
        for (; i + 32 <= dim; i += 32) {
            for (std::size_t j = 0; j < 4; ++j) {
                const auto key = simd::load8(k + i + 8 * j);
                for (std::size_t h = 0; h < Heads; ++h) {
                    const auto query = _mm256_loadu_ps(q + h * dim + i + 8 * j);
                    sums[h][j] = _mm256_fmadd_ps(query, key, sums[h][j]);
                }
            }
        }
        for (; i + 8 <= dim; i += 8) {
            const auto key = simd::load8(k + i);
            for (std::size_t h = 0; h < Heads; ++h) {
                const auto query = _mm256_loadu_ps(q + h * dim + i);
                sums[h][0] = _mm256_fmadd_ps(query, key, sums[h][0]);
            }
        }
        for (std::size_t h = 0; h < Heads; ++h) {
            const auto a = _mm256_add_ps(sums[h][0], sums[h][1]);
            const auto b = _mm256_add_ps(sums[h][2], sums[h][3]);
            float dot = simd::sum(_mm256_add_ps(a, b));
            for (auto j = i; j < dim; ++j) {
                dot += q[h * dim + j] * static_cast<float>(k[j]);
            }
            rows[h * stride + run.column + token] = scale * dot;
        }
    }
}

// Keep a channel tile live in registers across both sides of the wrap.
template<std::size_t Heads, std::size_t Vectors, class T>
void value_tile(const Run<T> (&runs)[2], std::size_t dim, const float* rows,
                std::size_t stride, float* output, std::size_t channel, bool add) noexcept {
    __m256 sums[Heads][Vectors]{};
    for (const auto& run : runs) {
        for (std::size_t token = 0; token < run.length; ++token) {
            __m256 weights[Heads];
            for (std::size_t h = 0; h < Heads; ++h) {
                weights[h] = _mm256_broadcast_ss(rows + h * stride + run.column + token);
            }
            const auto* v = run.values + token * dim + channel;
            for (std::size_t j = 0; j < Vectors; ++j) {
                const auto value = simd::load8(v + j * 8);
                for (std::size_t h = 0; h < Heads; ++h) {
                    sums[h][j] = _mm256_fmadd_ps(weights[h], value, sums[h][j]);
                }
            }
        }
    }
    for (std::size_t h = 0; h < Heads; ++h) {
        for (std::size_t j = 0; j < Vectors; ++j) {
            auto* dst = output + h * dim + channel + 8 * j;
            auto result = sums[h][j];
            if (add) {
                result = _mm256_add_ps(_mm256_loadu_ps(dst), result);
            }
            _mm256_storeu_ps(dst, result);
        }
    }
}

template<std::size_t Heads, class T>
void value_block(const Run<T> (&runs)[2], std::size_t dim, const float* rows,
                 std::size_t stride, float* output, bool add) noexcept {
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        value_tile<Heads, 4>(runs, dim, rows, stride, output, i, add);
    }
    for (; i + 8 <= dim; i += 8) {
        value_tile<Heads, 1>(runs, dim, rows, stride, output, i, add);
    }
    for (; i < dim; ++i) {
        for (std::size_t h = 0; h < Heads; ++h) {
            float total = 0.0f;
            for (const auto& run : runs) {
                for (std::size_t token = 0; token < run.length; ++token) {
                    const float weight = rows[h * stride + run.column + token];
                    total += weight * static_cast<float>(run.values[token * dim + i]);
                }
            }
            auto& dst = output[h * dim + i];
            dst = add ? dst + total : total;
        }
    }
}

template<std::size_t Heads, class T>
void attend(const Run<T> (&runs)[2], std::size_t dim, float scale, const float* q,
            float* output, float* rows, std::size_t stride, ExpMode mode) noexcept {
    for (const auto& run : runs) {
        score_run<Heads>(q, run, dim, scale, rows, stride);
    }
    const auto count = runs[0].length + runs[1].length;
    for (std::size_t h = 0; h < Heads; ++h) {
        simd::softmax(rows + h * stride, count, mode);
    }

    // Bound the FP32 accumulation chain. Logical boundaries keep rounding
    // independent of the physical position of the wrap.
    constexpr std::size_t block = 32;
    for (std::size_t begin = 0; begin < count; begin += block) {
        const Run<T> part[2] = {runs[0].slice(begin, begin + block, dim),
                                runs[1].slice(begin, begin + block, dim)};
        value_block<Heads>(part, dim, rows, stride, output, begin != 0);
    }
}

} // namespace

std::size_t scratch_floats(const Config& c) noexcept {
    if (!detail::valid_config(c)) {
        return 0;
    }
    return row_stride(c) * (c.num_q_heads == c.num_kv_heads ? 1 : 2);
}

template<KVElement T>
Status attention_forward(const Config& c, std::span<const float> queries, KVCache<T> cache,
                         std::span<float> output, std::span<float> scratch, ExpMode mode) noexcept {
    const auto status = detail::validate(c, queries, cache, output);
    if (status != Status::ok) {
        return status;
    }
    if (mode != ExpMode::polynomial && mode != ExpMode::standard) {
        return Status::invalid_config;
    }
    if (scratch.size() < scratch_floats(c)) {
        return Status::insufficient_scratch;
    }
    if (reinterpret_cast<std::uintptr_t>(scratch.data()) % scratch_alignment != 0) {
        return Status::misaligned_scratch;
    }
    if (detail::overlaps(scratch, output) || detail::touches_inputs(scratch, queries, cache)) {
        return Status::overlapping_buffers;
    }

    const auto dim = c.head_dim;
    const auto scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
    const auto stride = row_stride(c);
    const auto group = c.num_q_heads / c.num_kv_heads;
    for (std::size_t t = 0; t < c.query_tokens; ++t) {
        const auto count = visible_tokens(c, t);
        const auto split = std::min(count, c.capacity - c.first);
        for (std::size_t g = 0; g < c.num_kv_heads; ++g) {
            const auto* k = cache.keys.data() + g * c.capacity * dim;
            const auto* v = cache.values.data() + g * c.capacity * dim;
            const Run<T> runs[2] = {
                {k + c.first * dim, v + c.first * dim, 0, split},
                {k, v, split, count - split}
            };
            const auto base = (t * c.num_q_heads + g * group) * dim;
            const auto* q = queries.data() + base;
            auto* out = output.data() + base;
            // Two adjacent queries in the same group reuse each decoded K and V.
            std::size_t h = 0;
            for (; h + 2 <= group; h += 2) {
                attend<2>(runs, dim, scale, q + h * dim, out + h * dim,
                          scratch.data(), stride, mode);
            }
            if (h < group) {
                attend<1>(runs, dim, scale, q + h * dim, out + h * dim,
                          scratch.data(), stride, mode);
            }
        }
    }
    return Status::ok;
}

template Status attention_forward(const Config&, std::span<const float>, KVCache<float>,
                                  std::span<float>, std::span<float>, ExpMode) noexcept;
template Status attention_forward(const Config&, std::span<const float>, KVCache<BFloat16>,
                                  std::span<float>, std::span<float>, ExpMode) noexcept;
template Status attention_forward(const Config&, std::span<const float>, KVCache<Float16>,
                                  std::span<float>, std::span<float>, ExpMode) noexcept;

} // namespace draft_mla
