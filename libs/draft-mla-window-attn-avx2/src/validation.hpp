#pragma once

#include "draft_mla/attention.hpp"

#include <cstdint>
#include <limits>

namespace draft_mla::detail {

inline bool valid_config(const Config& c) noexcept {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    return c.query_tokens > 0 && c.query_tokens <= c.window &&
           c.window <= max_window && c.window <= c.capacity && c.first < c.capacity &&
           c.num_kv_heads > 0 && c.num_q_heads > 0 && c.num_q_heads % c.num_kv_heads == 0 &&
           c.head_dim > 0 && c.query_tokens <= limit / c.num_q_heads / c.head_dim &&
           c.capacity <= limit / c.num_kv_heads / c.head_dim &&
           (c.mask == Mask::causal || c.mask == Mask::bidirectional_block);
}

template<class A, class B>
bool overlaps(std::span<A> a, std::span<B> b) noexcept {
    const auto left = reinterpret_cast<std::uintptr_t>(a.data());
    const auto right = reinterpret_cast<std::uintptr_t>(b.data());
    return left <= right ? right - left < a.size_bytes() : left - right < b.size_bytes();
}

template<class T, class U>
bool touches_inputs(std::span<U> region, std::span<const float> q, KVCache<T> kv) noexcept {
    return overlaps(region, q) || overlaps(region, kv.keys) || overlaps(region, kv.values);
}

template<class T, class U>
Status validate(const Config& c, std::span<const float> q, KVCache<T> kv,
                std::span<U> out) noexcept {
    if (!valid_config(c)) {
        return Status::invalid_config;
    }
    const auto q_count = c.query_tokens * c.num_q_heads * c.head_dim;
    const auto kv_count = c.num_kv_heads * c.capacity * c.head_dim;
    if (q.size() < q_count || out.size() < q_count ||
        kv.keys.size() < kv_count || kv.values.size() < kv_count) {
        return Status::insufficient_buffer;
    }
    return touches_inputs(out, q, kv) ? Status::overlapping_buffers : Status::ok;
}

} // namespace draft_mla::detail
