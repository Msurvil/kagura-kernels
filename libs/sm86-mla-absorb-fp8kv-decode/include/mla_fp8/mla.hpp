// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace mla_fp8 {

inline constexpr int d_c = 512;
inline constexpr int d_rope = 64;
inline constexpr int max_seq_len = 65536;
inline constexpr int max_top_k = 2048;
inline constexpr int max_splits = 1024;

// All tensors are contiguous, row-major. Scale is applied to the entire logit.
struct Plan {
    int rows;           // M in [1,8]
    int heads;          // [1,128]
    int splits;         // [1,1024]
    int block_size;     // 32, 64, 128, 256 or 512 channels per FP32 scale
    float softmax_scale;
};

struct Metadata {
    std::int32_t seq_len; // number of cache tokens, shared by the query rows
    std::int32_t top_k;   // zero = dense, otherwise indices are [rows,top_k]
};

struct Query {
    const float* absorbed;  // [rows,heads,d_c]
    const float* rope;      // [rows,heads,d_rope], already rotated
};

struct Fp32KV {
    const float* c_kv;     // [seq_len,d_c]
    const float* k_pe;     // [seq_len,d_rope], already rotated
};

struct PackedKV {
    const std::uint8_t* c_kv;
    const std::uint8_t* k_pe;
    const float* c_scales; // [seq_len,d_c/block_size]
    const float* k_scales; // [seq_len,max(1,d_rope/block_size)]
};

struct PackedStorage {
    std::uint8_t* c_kv;
    std::uint8_t* k_pe;
    float* c_scales;
    float* k_scales;

    PackedKV view() const noexcept { return {c_kv, k_pe, c_scales, k_scales}; }
};

// For explicit MLA, q_nope has shape [rows,heads,key_dim]. Matrices are
// [heads,key_dim,d_c] and [heads,value_dim,d_c], respectively.
struct Projections {
    int key_dim;
    int value_dim;
    const float* w_key;
    const float* w_value;
};

struct Partials {
    float* out_partial; // unnormalized [rows,heads,splits,d_c]
    float* max_l;       // [rows,heads,splits]
    float* sum_exp;     // [rows,heads,splits]
};

bool valid(Plan plan) noexcept;
bool valid(Metadata meta) noexcept;
std::size_t workspace_floats(Plan plan);
Partials partition(Plan plan, float* workspace);

// E4M3fn, round to nearest even, saturate finite overflow and infinity.
// Signed zeros and the signs of the two NaN codes are preserved.
std::uint8_t encode(float x) noexcept;
float decode(std::uint8_t code) noexcept;
void pack_kv(int tokens, int block_size, Fp32KV in, PackedStorage out);
void unpack_kv(int tokens, int block_size, PackedKV in, float* c_kv, float* k_pe);

void absorb_queries(Plan plan, Projections weights, const float* q_nope, float* absorbed);
void project_values(Plan plan, Projections weights, const float* latent, float* values);

// All decode paths consume exactly the supplied list, ignoring out-of-range
// indices (including -1 padding). Duplicates contribute multiple times.
// Explicit output: [rows,heads,value_dim]. All latent outputs: [rows,heads,d_c].
void explicit_fp32(Plan plan, Metadata meta, Projections weights, const float* q_nope,
                   const float* q_rope, Fp32KV kv, const std::int32_t* indices, float* values);
void absorbed_fp32(Plan plan, Metadata meta, Query query, Fp32KV kv,
                   const std::int32_t* indices, float* latent);
void split_fp32(Plan plan, Metadata meta, Query query, Fp32KV kv,
                const std::int32_t* indices, Partials scratch, float* latent);
void split_fp8(Plan plan, Metadata meta, Query query, PackedKV kv,
               const std::int32_t* indices, Partials scratch, float* latent);
void reduce_splits(Plan plan, Partials scratch, float* latent);

} // namespace mla_fp8
