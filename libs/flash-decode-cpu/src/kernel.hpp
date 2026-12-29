// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace fdc::detail {

template<KVType Type>
using Element = std::conditional_t<Type == KVType::FP32, float, std::uint16_t>;

inline constexpr std::size_t tile_size = 32;
// Strided token rows can be a full page apart. Stay inside the mapped tile.
inline constexpr std::size_t prefetch_distance = 4;

// A group shares each K/V load among up to four consecutive query heads.
// Scratch size is independent of the sequence length and the GQA ratio.
template<class Ops, KVType Type, std::size_t Heads>
void group(const Params& p, std::size_t begin, std::size_t end, Split out,
           std::size_t kv_head, std::size_t q_head, double scale) noexcept {
    const auto dim = p.head_dim;
    const auto stride = p.n_kv_heads * dim;
    const auto* query = p.query.data() + q_head * dim;
    const auto* keys = static_cast<const Element<Type>*>(p.key);
    const auto* values = static_cast<const Element<Type>*>(p.value);
    alignas(64) double acc[Heads][max_dim]{};
    double maximum[Heads];
    double sum[Heads]{};
    std::fill_n(maximum, Heads, -std::numeric_limits<double>::infinity());

    for (auto pos = begin; pos < end;) {
        auto count = std::min(tile_size, end - pos);
        auto physical = pos;
        if (!p.block_table.empty()) {
            const auto offset = pos % p.block_size;
            count = std::min(count, p.block_size - offset);
            physical = p.block_table[pos / p.block_size] * p.block_size + offset;
        }
        const auto base = physical * stride + kv_head * dim;
        alignas(64) double scores[tile_size][Heads];
        double next[Heads];
        std::copy_n(maximum, Heads, next);
        for (std::size_t j = 0; j < count; ++j) {
            if (j + prefetch_distance < count)
                Ops::prefetch(keys + base + (j + prefetch_distance) * stride, dim);
            Ops::template dot<Type, Heads>(query, keys + base + j * stride, dim, scores[j]);
            for (std::size_t h = 0; h < Heads; ++h) {
                double x = scores[j][h] * scale;
                if (p.softcap > 0.0f) x = p.softcap * std::tanh(x / p.softcap);
                scores[j][h] = x;
                next[h] = std::max(next[h], x);
            }
        }

        // Express the previous numerator and denominator in the new exponent
        // frame. Every subsequent exponent in this tile is nonpositive.
        for (std::size_t h = 0; h < Heads; ++h) {
            if (next[h] > maximum[h]) {
                const double factor = std::exp(maximum[h] - next[h]);
                sum[h] *= factor;
                for (std::size_t i = 0; i < dim; ++i) acc[h][i] *= factor;
                maximum[h] = next[h];
            }
        }
        for (std::size_t j = 0; j < count; ++j) {
            for (std::size_t h = 0; h < Heads; ++h) {
                scores[j][h] = std::exp(scores[j][h] - maximum[h]);
                sum[h] += scores[j][h];
            }
            if (j + prefetch_distance < count)
                Ops::prefetch(values + base + (j + prefetch_distance) * stride, dim);
            Ops::template add<Type, Heads>(values + base + j * stride, dim, scores[j], acc);
        }
        pos += count;
    }

    for (std::size_t h = 0; h < Heads; ++h) {
        auto* row = out.partial_out.data() + (q_head + h) * dim;
        const auto inv = 1.0 / sum[h];
        for (std::size_t i = 0; i < dim; ++i) row[i] = static_cast<float>(acc[h][i] * inv);
        if (!out.max_logit.empty()) {
            out.max_logit[q_head + h] = maximum[h];
            out.sum_exp[q_head + h] = sum[h];
        }
    }
}

template<class Ops, KVType Type>
void run(const Params& p, std::size_t begin, std::size_t end, Split out) noexcept {
    const auto ratio = p.n_q_heads / p.n_kv_heads;
    const auto scale = 1.0 / std::sqrt(static_cast<double>(p.head_dim));
    for (std::size_t k = 0; k < p.n_kv_heads; ++k) {
        auto q = k * ratio;
        const auto limit = q + ratio;
        for (; limit - q >= 4; q += 4) group<Ops, Type, 4>(p, begin, end, out, k, q, scale);
        switch (limit - q) {
            case 3: group<Ops, Type, 3>(p, begin, end, out, k, q, scale); break;
            case 2: group<Ops, Type, 2>(p, begin, end, out, k, q, scale); break;
            case 1: group<Ops, Type, 1>(p, begin, end, out, k, q, scale); break;
        }
    }
}

template<class Ops>
void dispatch_type(const Params& p, std::size_t begin, std::size_t end, Split out) noexcept {
    switch (p.kv_type) {
        case KVType::FP32: run<Ops, KVType::FP32>(p, begin, end, out); break;
        case KVType::FP16: run<Ops, KVType::FP16>(p, begin, end, out); break;
        case KVType::BF16: run<Ops, KVType::BF16>(p, begin, end, out); break;
    }
}

}  // namespace fdc::detail
