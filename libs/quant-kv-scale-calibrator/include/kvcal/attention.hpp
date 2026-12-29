#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace kvcal {

struct AttentionShape {
    std::size_t kv_heads, query_heads, channels;
};

struct Distortion {
    double max_abs_err, rmse, sqnr_db;
    double kl;           // KL between softmax-normalized output vectors
    double attention_kl; // KL between attention distributions over tokens
    double signal_energy, error_energy;
};

// Dense, unmasked attention. Q is [N,Hq,D], K and V are [T,Hkv,D].
// Consecutive groups of Hq/Hkv query heads share a KV head.
std::vector<double> attention(AttentionShape shape, std::span<const float> queries,
                              std::span<const float> keys, std::span<const float> values);

// Mean attention probability per [token, KV head], suitable for calibrate().
std::vector<double> attention_weights(AttentionShape shape, std::span<const float> queries,
                                      std::span<const float> keys);

Distortion verify_attention(AttentionShape shape, std::span<const float> queries,
                            std::span<const float> keys, std::span<const float> values,
                            std::span<const float> reconstructed_keys,
                            std::span<const float> reconstructed_values);

} // namespace kvcal
