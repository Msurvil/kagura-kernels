#pragma once

#include "draft_mla/formats.hpp"

#include <concepts>
#include <cstddef>
#include <span>

namespace draft_mla {

inline constexpr std::size_t max_window = 384;
inline constexpr std::size_t scratch_alignment = 32; // bytes

enum class Mask { causal, bidirectional_block };
enum class ExpMode { polynomial, standard };
enum class Status {
    ok,
    invalid_config,
    insufficient_buffer,
    insufficient_scratch,
    misaligned_scratch,
    overlapping_buffers
};

struct Config {
    std::size_t window;
    std::size_t capacity;       // slots per KV head
    std::size_t first;          // physical slot of the oldest window token
    std::size_t query_tokens;   // queries correspond to the final tokens of the window
    std::size_t num_q_heads;
    std::size_t num_kv_heads;
    std::size_t head_dim;
    Mask mask = Mask::causal;
    std::size_t block_size = 0; // zero groups all queries into one bidirectional block
};

template<class T>
concept KVElement = std::same_as<T, float> || std::same_as<T, BFloat16> ||
                    std::same_as<T, Float16>;

template<KVElement T>
struct KVCache {
    // Each tensor is packed as [KV head][physical slot][channel].
    std::span<const T> keys;
    std::span<const T> values;
};

// Returns zero for invalid configurations. Only scratch needs special alignment.
[[nodiscard]] std::size_t scratch_floats(const Config& config) noexcept;

// Queries and output use [query token][query head][channel]. Writable regions
// must be disjoint from one another and from inputs. Errors leave them untouched.
template<KVElement T>
[[nodiscard]] Status attention_forward(const Config& config,
                                       std::span<const float> queries,
                                       KVCache<T> cache,
                                       std::span<float> output,
                                       std::span<float> scratch,
                                       ExpMode mode = ExpMode::polynomial) noexcept;

// Scalar oracle with double products, logits, softmax, weighted sums and output.
template<KVElement T>
[[nodiscard]] Status attention_reference(const Config& config,
                                         std::span<const float> queries,
                                         KVCache<T> cache,
                                         std::span<double> output) noexcept;

} // namespace draft_mla
