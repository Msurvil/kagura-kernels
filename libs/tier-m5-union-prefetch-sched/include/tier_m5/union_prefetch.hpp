#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tier_m5 {

constexpr std::size_t kMaxSpeculativeTokens = 8;
constexpr std::size_t kDefaultSpeculativeTokens = 5;

enum class PredictionHorizon : std::uint8_t { one_step = 1, two_step = 2 };

struct RoutingChoice {
  std::uint32_t expert_id = 0;
  float gate_weight = 0.0F;
};

struct TokenRouting {
  std::span<const RoutingChoice> choices{};
};

struct TransitionEntry {
  std::uint32_t expert_id = 0;
  float probability = 0.0F;
};

class TransitionModel {
 public:
  TransitionModel(std::size_t expert_count, std::size_t top_r = 8,
                  float ema_alpha = 0.1F);

  std::size_t expert_count() const noexcept { return expert_count_; }
  std::size_t top_r() const noexcept { return top_r_; }
  float ema_alpha() const noexcept { return ema_alpha_; }

  bool set_row(std::uint32_t current_expert, PredictionHorizon horizon,
               std::span<const TransitionEntry> entries) noexcept;
  bool set_rows(std::uint32_t current_expert,
                std::span<const TransitionEntry> one_step,
                std::span<const TransitionEntry> two_step) noexcept;
  bool update_row_ema(std::uint32_t current_expert,
                      std::span<const TransitionEntry> one_step,
                      std::span<const TransitionEntry> two_step) noexcept;

  std::span<const TransitionEntry> row(std::uint32_t current_expert,
                                       PredictionHorizon horizon) const noexcept;

 private:
  bool write_row(std::uint32_t current_expert, PredictionHorizon horizon,
                 std::span<const TransitionEntry> entries) noexcept;
  bool validate_entries(std::span<const TransitionEntry> entries) const noexcept;
  bool ema_row(std::uint32_t current_expert, PredictionHorizon horizon,
               std::span<const TransitionEntry> incoming) noexcept;
  std::span<TransitionEntry> mutable_row(std::uint32_t current_expert,
                                         PredictionHorizon horizon) noexcept;

  std::size_t expert_count_;
  std::size_t top_r_;
  float ema_alpha_;
  std::vector<TransitionEntry> one_rows_;
  std::vector<TransitionEntry> two_rows_;
  std::vector<std::uint8_t> one_counts_;
  std::vector<std::uint8_t> two_counts_;
  std::vector<TransitionEntry> scratch_;
  std::vector<TransitionEntry> ema_scratch_;
};

struct ExpertSpec {
  std::uint64_t size_bytes = 0;
  float weight_factor = 1.0F;
};

struct PrefetchCandidate {
  std::uint32_t expert_id = 0;
  float union_probability = 0.0F;
  float weight_factor = 0.0F;
  std::uint64_t size_bytes = 0;
  double expected_utility = 0.0;
  std::uint8_t token_mask = 0;
};

enum class ScheduleStatus : std::uint8_t {
  ok,
  invalid_request,
  capacity_exceeded,
};

struct ScheduleResult {
  ScheduleStatus status = ScheduleStatus::invalid_request;
  std::span<const PrefetchCandidate> ranked_candidates{};
  std::span<const PrefetchCandidate> selected{};
  std::uint64_t selected_bytes = 0;
  std::uint64_t candidate_bytes = 0;

  bool success() const noexcept { return status == ScheduleStatus::ok; }
};

struct EvaluationMetrics {
  double hit_rate = 0.0;
  double precision = 0.0;
  double recall = 0.0;
  double wasted_bytes_ratio = 0.0;
  std::size_t hits = 0;
  std::uint64_t prefetched_bytes = 0;
  std::uint64_t wasted_bytes = 0;
};

class UnionPrefetchScheduler {
 public:
  explicit UnionPrefetchScheduler(
      std::size_t expert_count,
      std::size_t max_tokens = kDefaultSpeculativeTokens);

  std::size_t expert_count() const noexcept { return expert_count_; }
  std::size_t max_tokens() const noexcept { return max_tokens_; }

  ScheduleResult schedule(const TransitionModel& transitions,
                          std::span<const TokenRouting> tokens,
                          std::span<const std::uint8_t> resident,
                          std::span<const ExpertSpec> experts,
                          std::uint64_t byte_budget,
                          PredictionHorizon horizon = PredictionHorizon::one_step) noexcept;

  // Removes selected candidates supported only by speculative positions at or
  // after rejected_position. Position zero rejects the complete plan.
  std::size_t cancel_stale_prefetch(std::size_t rejected_position) noexcept;
  std::span<const PrefetchCandidate> selected() const noexcept { return selected_; }
  std::span<const std::uint32_t> canceled_experts() const noexcept {
    return canceled_experts_;
  }

 private:
  void reset_generation(std::vector<std::uint32_t>& stamps,
                        std::uint32_t& generation) noexcept;

  std::size_t expert_count_;
  std::size_t max_tokens_;
  std::vector<float> token_probability_;
  std::vector<float> union_not_probability_;
  std::vector<std::uint32_t> token_stamps_;
  std::vector<std::uint32_t> union_stamps_;
  std::vector<std::uint8_t> union_token_masks_;
  std::vector<std::uint32_t> touched_;
  std::vector<std::uint32_t> union_ids_;
  std::vector<PrefetchCandidate> ranked_;
  std::vector<PrefetchCandidate> selected_;
  std::vector<std::uint32_t> canceled_experts_;
  std::uint32_t token_generation_ = 0;
  std::uint32_t union_generation_ = 0;
  std::size_t last_token_count_ = 0;
};

EvaluationMetrics evaluate_prefetch(std::span<const std::uint32_t> prefetched,
                                    std::span<const std::uint32_t> actual,
                                    std::span<const ExpertSpec> experts) noexcept;

}  // namespace tier_m5
