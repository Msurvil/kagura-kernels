#include "tier_m5/union_prefetch.hpp"

#include <array>

namespace tier_m5 {
namespace {

constexpr bool valid_horizon(PredictionHorizon horizon) noexcept {
  return horizon == PredictionHorizon::one_step ||
         horizon == PredictionHorizon::two_step;
}

bool finite_nonnegative(float value) noexcept {
  return std::isfinite(value) && value >= 0.0F;
}

}  // namespace

TransitionModel::TransitionModel(std::size_t expert_count, std::size_t top_r,
                                 float ema_alpha)
    : expert_count_(expert_count),
      top_r_(top_r),
      ema_alpha_(ema_alpha),
      one_rows_(expert_count * top_r),
      two_rows_(expert_count * top_r),
      one_counts_(expert_count, 0),
      two_counts_(expert_count, 0),
      scratch_(top_r * 2),
      ema_scratch_(top_r * 2) {
  if (expert_count_ == 0 || top_r_ == 0 || top_r_ > 255 ||
      !std::isfinite(ema_alpha_) || ema_alpha_ < 0.0F || ema_alpha_ > 1.0F) {
    throw std::invalid_argument("invalid transition model dimensions or EMA alpha");
  }
}

std::span<TransitionEntry> TransitionModel::mutable_row(
    std::uint32_t current_expert, PredictionHorizon horizon) noexcept {
  if (current_expert >= expert_count_ || !valid_horizon(horizon)) {
    return {};
  }
  const std::size_t offset = static_cast<std::size_t>(current_expert) * top_r_;
  if (horizon == PredictionHorizon::one_step) {
    return std::span<TransitionEntry>(one_rows_).subspan(offset, top_r_);
  }
  return std::span<TransitionEntry>(two_rows_).subspan(offset, top_r_);
}

std::span<const TransitionEntry> TransitionModel::row(
    std::uint32_t current_expert, PredictionHorizon horizon) const noexcept {
  if (current_expert >= expert_count_ || !valid_horizon(horizon)) {
    return {};
  }
  const std::size_t offset = static_cast<std::size_t>(current_expert) * top_r_;
  const std::size_t count = horizon == PredictionHorizon::one_step
                                ? one_counts_[current_expert]
                                : two_counts_[current_expert];
  if (horizon == PredictionHorizon::one_step) {
    return std::span<const TransitionEntry>(one_rows_).subspan(offset, count);
  }
  return std::span<const TransitionEntry>(two_rows_).subspan(offset, count);
}

bool TransitionModel::validate_entries(
    std::span<const TransitionEntry> entries) const noexcept {
  for (const TransitionEntry& entry : entries) {
    if (entry.expert_id >= expert_count_ ||
        !finite_nonnegative(entry.probability)) {
      return false;
    }
  }
  return true;
}

bool TransitionModel::write_row(std::uint32_t current_expert,
                                PredictionHorizon horizon,
                                std::span<const TransitionEntry> entries) noexcept {
  if (current_expert >= expert_count_ || !valid_horizon(horizon) ||
      !validate_entries(entries)) {
    return false;
  }
  std::fill(scratch_.begin(), scratch_.end(), TransitionEntry{});
  std::size_t count = 0;
  for (const TransitionEntry& incoming : entries) {
    std::size_t found = count;
    for (std::size_t i = 0; i < count; ++i) {
      if (scratch_[i].expert_id == incoming.expert_id) {
        found = i;
        break;
      }
    }
    if (found == count) {
      if (count < top_r_) {
        scratch_[count++] = incoming;
      } else {
        std::size_t weakest = 0;
        for (std::size_t i = 1; i < count; ++i) {
          if (scratch_[i].probability < scratch_[weakest].probability) {
            weakest = i;
          }
        }
        if (incoming.probability > scratch_[weakest].probability) {
          scratch_[weakest] = incoming;
        }
      }
    } else {
      scratch_[found].probability += incoming.probability;
    }
  }
  std::sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(count),
            [](const TransitionEntry& lhs, const TransitionEntry& rhs) {
              if (lhs.probability != rhs.probability) {
                return lhs.probability > rhs.probability;
              }
              return lhs.expert_id < rhs.expert_id;
            });
  const std::span<TransitionEntry> destination = mutable_row(current_expert, horizon);
  std::copy_n(scratch_.begin(), count, destination.begin());
  std::fill(destination.begin() + static_cast<std::ptrdiff_t>(count),
            destination.end(), TransitionEntry{});
  if (horizon == PredictionHorizon::one_step) {
    one_counts_[current_expert] = static_cast<std::uint8_t>(count);
  } else {
    two_counts_[current_expert] = static_cast<std::uint8_t>(count);
  }
  return true;
}

bool TransitionModel::set_row(std::uint32_t current_expert,
                              PredictionHorizon horizon,
                              std::span<const TransitionEntry> entries) noexcept {
  return write_row(current_expert, horizon, entries);
}

bool TransitionModel::set_rows(std::uint32_t current_expert,
                               std::span<const TransitionEntry> one_step,
                               std::span<const TransitionEntry> two_step) noexcept {
  if (!validate_entries(one_step) || !validate_entries(two_step)) {
    return false;
  }
  return write_row(current_expert, PredictionHorizon::one_step, one_step) &&
         write_row(current_expert, PredictionHorizon::two_step, two_step);
}

bool TransitionModel::ema_row(std::uint32_t current_expert,
                              PredictionHorizon horizon,
                              std::span<const TransitionEntry> incoming) noexcept {
  if (current_expert >= expert_count_ || !valid_horizon(horizon) ||
      !validate_entries(incoming)) {
    return false;
  }
  const std::span<const TransitionEntry> old = row(current_expert, horizon);
  if (old.size() + incoming.size() > ema_scratch_.size()) {
    return false;
  }
  std::size_t count = 0;
  for (const TransitionEntry& value : old) {
    ema_scratch_[count++] = {value.expert_id, value.probability * (1.0F - ema_alpha_)};
  }
  for (const TransitionEntry& value : incoming) {
    std::size_t found = count;
    for (std::size_t i = 0; i < count; ++i) {
      if (ema_scratch_[i].expert_id == value.expert_id) {
        found = i;
        break;
      }
    }
    if (found != count) {
      ema_scratch_[found].probability += value.probability * ema_alpha_;
    } else {
      ema_scratch_[count++] = {value.expert_id, value.probability * ema_alpha_};
    }
  }
  return write_row(current_expert, horizon,
                   std::span<const TransitionEntry>(ema_scratch_).first(count));
}

bool TransitionModel::update_row_ema(
    std::uint32_t current_expert, std::span<const TransitionEntry> one_step,
    std::span<const TransitionEntry> two_step) noexcept {
  if (!validate_entries(one_step) || !validate_entries(two_step)) {
    return false;
  }
  return ema_row(current_expert, PredictionHorizon::one_step, one_step) &&
         ema_row(current_expert, PredictionHorizon::two_step, two_step);
}

UnionPrefetchScheduler::UnionPrefetchScheduler(std::size_t expert_count,
                                               std::size_t max_tokens)
    : expert_count_(expert_count),
      max_tokens_(max_tokens),
      token_probability_(expert_count, 0.0F),
      union_not_probability_(expert_count, 1.0F),
      token_stamps_(expert_count, 0),
      union_stamps_(expert_count, 0),
      union_token_masks_(expert_count, 0),
      touched_(expert_count),
      union_ids_(expert_count),
      ranked_(expert_count),
      selected_(expert_count),
      canceled_experts_(expert_count) {
  if (expert_count_ == 0 || max_tokens_ == 0 || max_tokens_ > kMaxSpeculativeTokens) {
    throw std::invalid_argument("invalid scheduler dimensions");
  }
}

void UnionPrefetchScheduler::reset_generation(
    std::vector<std::uint32_t>& stamps, std::uint32_t& generation) noexcept {
  ++generation;
  if (generation == 0) {
    std::fill(stamps.begin(), stamps.end(), 0U);
    generation = 1;
  }
}

ScheduleResult UnionPrefetchScheduler::schedule(
    const TransitionModel& transitions, std::span<const TokenRouting> tokens,
    std::span<const std::uint8_t> resident, std::span<const ExpertSpec> experts,
    std::uint64_t byte_budget, PredictionHorizon horizon) noexcept {
  ScheduleResult result;
  ranked_.clear();
  selected_.clear();
  canceled_experts_.clear();
  last_token_count_ = tokens.size();
  if (transitions.expert_count() != expert_count_ || tokens.empty() ||
      tokens.size() > max_tokens_ || tokens.size() > kMaxSpeculativeTokens ||
      experts.size() < expert_count_ ||
      (!resident.empty() && resident.size() < expert_count_)) {
    result.status = tokens.size() > max_tokens_ ? ScheduleStatus::capacity_exceeded
                                                : ScheduleStatus::invalid_request;
    return result;
  }

  reset_generation(union_stamps_, union_generation_);
  union_ids_.clear();
  for (std::size_t token_index = 0; token_index < tokens.size(); ++token_index) {
    reset_generation(token_stamps_, token_generation_);
    touched_.clear();
    for (const RoutingChoice& choice : tokens[token_index].choices) {
      if (choice.expert_id >= expert_count_ || !finite_nonnegative(choice.gate_weight)) {
        result.status = ScheduleStatus::invalid_request;
        return result;
      }
      const std::span<const TransitionEntry> row =
          transitions.row(choice.expert_id, horizon);
      for (const TransitionEntry& transition : row) {
        if (transition.expert_id >= expert_count_ ||
            !finite_nonnegative(transition.probability)) {
          result.status = ScheduleStatus::invalid_request;
          return result;
        }
        const float contribution = choice.gate_weight * transition.probability;
        if (contribution <= 0.0F) {
          continue;
        }
        const std::uint32_t next = transition.expert_id;
        if (token_stamps_[next] != token_generation_) {
          token_stamps_[next] = token_generation_;
          token_probability_[next] = 0.0F;
          touched_.push_back(next);
        }
        token_probability_[next] += contribution;
      }
    }
    for (const std::uint32_t next : touched_) {
      const float probability = std::min(1.0F, std::max(0.0F, token_probability_[next]));
      if (union_stamps_[next] != union_generation_) {
        union_stamps_[next] = union_generation_;
        union_not_probability_[next] = 1.0F;
        union_token_masks_[next] = 0;
        union_ids_.push_back(next);
      }
      union_not_probability_[next] *= (1.0F - probability);
      union_token_masks_[next] = static_cast<std::uint8_t>(
          union_token_masks_[next] | (static_cast<std::uint8_t>(1U) << token_index));
    }
  }

  for (const std::uint32_t expert_id : union_ids_) {
    if (!resident.empty() && resident[expert_id] != 0) {
      continue;
    }
    const float probability = std::min(1.0F, std::max(0.0F,
        1.0F - union_not_probability_[expert_id]));
    const ExpertSpec& spec = experts[expert_id];
    if (probability <= 0.0F) {
      continue;
    }
    if (!finite_nonnegative(spec.weight_factor) || spec.size_bytes == 0) {
      result.status = ScheduleStatus::invalid_request;
      return result;
    }
    const double utility = static_cast<double>(probability) *
                           static_cast<double>(spec.weight_factor) /
                           static_cast<double>(spec.size_bytes);
    ranked_.push_back({expert_id, probability, spec.weight_factor,
                       spec.size_bytes, utility, union_token_masks_[expert_id]});
  }
  std::sort(ranked_.begin(), ranked_.end(), [](const PrefetchCandidate& lhs,
                                               const PrefetchCandidate& rhs) {
    if (lhs.expected_utility != rhs.expected_utility) {
      return lhs.expected_utility > rhs.expected_utility;
    }
    return lhs.expert_id < rhs.expert_id;
  });
  std::uint64_t candidate_bytes = 0;
  for (const PrefetchCandidate& candidate : ranked_) {
    if (candidate.size_bytes > std::numeric_limits<std::uint64_t>::max() - candidate_bytes) {
      result.status = ScheduleStatus::invalid_request;
      return result;
    }
    candidate_bytes += candidate.size_bytes;
  }
  std::uint64_t selected_bytes = 0;
  for (const PrefetchCandidate& candidate : ranked_) {
    if (candidate.size_bytes >
        std::numeric_limits<std::uint64_t>::max() - selected_bytes) {
      result.status = ScheduleStatus::invalid_request;
      return result;
    }
    if (candidate.size_bytes > byte_budget - selected_bytes) {
      break;
    }
    selected_.push_back(candidate);
    selected_bytes += candidate.size_bytes;
  }
  result.status = ScheduleStatus::ok;
  result.ranked_candidates = ranked_;
  result.selected = selected_;
  result.selected_bytes = selected_bytes;
  result.candidate_bytes = candidate_bytes;
  return result;
}

std::size_t UnionPrefetchScheduler::cancel_stale_prefetch(
    std::size_t rejected_position) noexcept {
  canceled_experts_.clear();
  if (rejected_position >= last_token_count_) {
    return 0;
  }
  const std::uint8_t valid_mask = rejected_position == 0
                                      ? 0
                                      : static_cast<std::uint8_t>((1U << rejected_position) - 1U);
  std::size_t kept = 0;
  for (const PrefetchCandidate& candidate : selected_) {
    if ((candidate.token_mask & valid_mask) == 0) {
      canceled_experts_.push_back(candidate.expert_id);
    } else {
      selected_[kept++] = candidate;
    }
  }
  selected_.resize(kept);
  return canceled_experts_.size();
}

EvaluationMetrics evaluate_prefetch(std::span<const std::uint32_t> prefetched,
                                    std::span<const std::uint32_t> actual,
                                    std::span<const ExpertSpec> experts) noexcept {
  EvaluationMetrics metrics;
  std::size_t hits = 0;
  for (const std::uint32_t id : actual) {
    if (std::find(prefetched.begin(), prefetched.end(), id) != prefetched.end()) {
      ++hits;
    }
  }
  metrics.hits = hits;
  metrics.hit_rate = actual.empty() ? 0.0 : static_cast<double>(hits) / actual.size();
  metrics.recall = metrics.hit_rate;
  metrics.precision = prefetched.empty() ? 0.0
                                         : static_cast<double>(hits) / prefetched.size();
  for (const std::uint32_t id : prefetched) {
    if (id >= experts.size()) {
      continue;
    }
    if (experts[id].size_bytes <= std::numeric_limits<std::uint64_t>::max() -
                                    metrics.prefetched_bytes) {
      metrics.prefetched_bytes += experts[id].size_bytes;
    }
    if (std::find(actual.begin(), actual.end(), id) == actual.end() &&
        experts[id].size_bytes <= std::numeric_limits<std::uint64_t>::max() -
                                      metrics.wasted_bytes) {
      metrics.wasted_bytes += experts[id].size_bytes;
    }
  }
  metrics.wasted_bytes_ratio = metrics.prefetched_bytes == 0
                                   ? 0.0
                                   : static_cast<double>(metrics.wasted_bytes) /
                                         metrics.prefetched_bytes;
  return metrics;
}

}  // namespace tier_m5
