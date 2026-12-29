// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace fdc {

enum class KVType { FP32, FP16, BF16 };
enum class Backend { Auto, Scalar, AVX2 };
enum class Status { Ok, InvalidArgument, UnsupportedBackend };

// One decode token. All arrays are caller-owned, dense and row-major.
// n_q_heads must be a positive multiple of n_kv_heads.
struct Params {
    std::size_t seq_len{};
    std::size_t n_q_heads{};
    std::size_t n_kv_heads{};
    std::size_t head_dim{};  // 64, 128, 192, or 256
    KVType kv_type{KVType::FP32};
    std::span<const float> query{};  // [n_q_heads, head_dim]
    const void* key{};              // float or uint16_t storage, according to kv_type
    const void* value{};

    // Empty table: [seq_len, n_kv_heads, head_dim].
    // Paged: [num_blocks, block_size, n_kv_heads, head_dim].
    std::span<const std::uint32_t> block_table{};  // logical -> physical block
    std::size_t block_size{};
    std::size_t num_blocks{};  // physical capacity

    std::size_t window_size{};  // 0 = entire sequence, otherwise the last W tokens
    float softcap{};            // 0 = disabled, otherwise positive and finite
    Backend backend{Backend::Auto};
};

// Normalized output [n_q_heads, head_dim] and two arrays [n_q_heads].
// sum_exp = sum(exp(logit - max_logit)). Empty splits return (0, -inf, 0).
struct Split {
    std::span<float> partial_out;
    std::span<double> max_logit;
    std::span<double> sum_exp;
};

[[nodiscard]] Backend best_backend() noexcept;

// Outputs must be disjoint from inputs. Empty sequences produce zeros.
[[nodiscard]] Status flash_decode(const Params& params, std::span<float> output) noexcept;

// Split the visible suffix into num_splits balanced, disjoint ranges. Each
// zero-based split_index can run independently with its own output buffers.
[[nodiscard]] Status flash_decode_split_kv(const Params& params, std::size_t split_index,
                                           std::size_t num_splits, Split output) noexcept;

[[nodiscard]] Status flash_decode_reduce_splits(std::size_t n_q_heads, std::size_t head_dim,
                                                std::span<const Split> splits,
                                                std::span<float> output) noexcept;

}  // namespace fdc
