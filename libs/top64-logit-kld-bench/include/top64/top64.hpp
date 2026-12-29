// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace top64 {

inline constexpr std::size_t k = 64;

struct TopKRecord {
    std::uint32_t target_token_id{};
    float target_logit{};
    double log_sum_exp{};
    double tail_prob{};
    std::array<std::uint32_t, k> ids{};
    std::array<float, k> logits{};
};

struct TopKLogitArchive {
    static constexpr std::size_t header_bytes = 32;
    static constexpr std::size_t record_bytes = 536;
    static constexpr std::uint16_t version = 1;

    std::uint32_t vocab_size{};
    std::uint64_t model_tag_hash{};
    std::vector<TopKRecord> records;

    [[nodiscard]] std::vector<std::byte> serialize() const;
    [[nodiscard]] static TopKLogitArchive deserialize(std::span<const std::byte> bytes);
};

enum class Backend { Auto, Scalar, AVX2 };
[[nodiscard]] bool avx2_available() noexcept;

// The following operations allocate no memory on valid inputs.
// Explicit AVX2 requires hardware FMA and OS support for YMM state.
[[nodiscard]] TopKRecord extract_topk_record(std::span<const float> logits,
                                             std::uint32_t target_token_id,
                                             Backend backend = Backend::Auto);

struct Comparison {
    double kl_shared{}, js_shared{}; // Exact contributions on the ID intersection.
    double kl{}, kl_lower{}, kl_upper{};
    double js{}, js_lower{}, js_upper{};
    bool top1_match{};
    double top5_overlap{};          // Intersection size divided by five.
    double top1_prob_delta{};       // Candidate maximum minus reference maximum.
    double target_nll_delta{};      // Candidate minus reference, in nats.
    double reference_nll{}, candidate_nll{};
    double cosine_similarity{};     // ID-aligned sparse logits, zero outside each top 64.
};

// Inputs must be extracted or validated records for the same target and vocabulary.
// min_cand_logit is a guaranteed lower bound on ALL candidate logits.
[[nodiscard]] Comparison compare_sparse_records(
    const TopKRecord& reference, const TopKRecord& candidate, std::uint32_t vocab_size,
    std::optional<float> min_cand_logit = std::nullopt, Backend backend = Backend::Auto);

struct Gate {
    double max_mean_kld = std::numeric_limits<double>::infinity();
    double max_top1_disagreement = 1.0;
};

struct SuiteSummary {
    std::uint64_t tokens{};
    double mean_kld{}, mean_kl_lower{}, mean_kl_upper{};
    double mean_js{}, mean_js_lower{}, mean_js_upper{};
    double top1_disagreement{}, mean_top5_overlap{}, mean_top1_prob_delta{};
    double mean_cosine_similarity{}, mean_target_nll_delta{};
    double reference_ppl{}, candidate_ppl{}, delta_ppl{};
    bool passed{};
    [[nodiscard]] std::string markdown() const;
    [[nodiscard]] std::string json() const;
};

class SuiteAggregator {
public:
    void add(const Comparison& result) noexcept;
    [[nodiscard]] SuiteSummary summary(Gate gate = {}) const;

private:
    std::uint64_t count_{}, disagreements_{};
    Comparison sums_{};
};

} // namespace top64
