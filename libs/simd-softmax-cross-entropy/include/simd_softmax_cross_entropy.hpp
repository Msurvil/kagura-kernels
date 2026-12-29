// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace simd_ce {

enum class Backend { Auto, Scalar, AVX2 };

// Auto and AVX2 both fall back to Scalar if AVX2 + FMA is unavailable.
[[nodiscard]] Backend selected_backend(Backend requested = Backend::Auto) noexcept;

// Inputs must contain vocab_size > 0 finite logits. Exact in-place operation is supported.
void log_softmax_fp32(const float* logits, float* output, std::size_t vocab_size,
                      Backend backend = Backend::Auto);

// Natural-log loss. An ignored target contributes zero to a sum.
[[nodiscard]] double cross_entropy_token(
    const float* logits, std::size_t vocab_size, std::int64_t target_id,
    std::optional<std::int64_t> ignore_index = std::nullopt, Backend backend = Backend::Auto);

class PplAccumulator {
public:
    // bytes is the number of source bytes represented by this token.
    void add_nll(double nll, std::uint64_t bytes = 0);
    // Returns false and skips both counts for an ignored target.
    bool add_token(const float* logits, std::size_t vocab_size, std::int64_t target_id,
                   std::uint64_t bytes = 0, std::optional<std::int64_t> ignore_index = std::nullopt,
                   Backend backend = Backend::Auto);

    [[nodiscard]] std::uint64_t token_count() const noexcept { return tokens_; }
    [[nodiscard]] std::uint64_t byte_count() const noexcept { return bytes_; }
    [[nodiscard]] double total_nll() const noexcept { return sum_ + correction_; }
    [[nodiscard]] double mean_nll() const noexcept;
    [[nodiscard]] double perplexity() const noexcept;
    [[nodiscard]] double bits_per_byte() const noexcept;

private:
    std::uint64_t tokens_ = 0;
    std::uint64_t bytes_ = 0;
    double sum_ = 0;
    double correction_ = 0;
};

struct LogitMetrics {
    double kl_ref_cand;  // D_KL(softmax(ref) || softmax(cand)), in nats
    double kl_cand_ref;
    double js_divergence;  // equal mixture, in nats
    double max_abs_diff;   // raw logits, as are RMSE and cosine
    double rmse;
    double cosine_similarity;
    bool top1_match;
    double top5_overlap;   // intersection size / min(5, vocab_size)
};

// After computing the normalizers, all diagnostics share one fused pass.
// Optional disjoint scratch of 2 * vocab_size floats allows a single read of each input.
[[nodiscard]] LogitMetrics compare_logit_distributions(
    const float* ref_logits, const float* cand_logits, std::size_t vocab_size,
    Backend backend = Backend::Auto, std::span<float> scratch = {});

}  // namespace simd_ce
