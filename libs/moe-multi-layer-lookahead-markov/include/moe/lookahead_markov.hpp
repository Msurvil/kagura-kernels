/*
 * moe-multi-layer-lookahead-markov
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <istream>
#include <limits>
#include <ostream>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#define MOE_LOOKAHEAD_HAS_AVX2 1
#else
#define MOE_LOOKAHEAD_HAS_AVX2 0
#endif

namespace moe {

using ExpertId = std::uint16_t;
using LayerId = std::uint16_t;
using TokenStep = std::uint32_t;

inline constexpr std::size_t kMaxLookahead = 3;
inline constexpr std::size_t kMaxTopK = 8;
inline constexpr std::size_t kDefaultMarkovCapacity = 8;
inline constexpr std::size_t kMaxLayers = 8;
inline constexpr std::size_t kMaxExperts = 384;

struct RoutingEvent {
  TokenStep token_step = 0;
  LayerId layer = 0;
  std::vector<ExpertId> expert_ids;
};

struct Trace {
  std::uint16_t num_layers = 0;
  std::uint16_t num_experts = 0;
  std::uint16_t top_k = 0;
  std::uint32_t token_count = 0;
  std::vector<RoutingEvent> events;

  [[nodiscard]] const RoutingEvent* event_at(TokenStep token, LayerId layer) const noexcept {
    if (token >= token_count || layer >= num_layers) return nullptr;
    const std::size_t index = static_cast<std::size_t>(token) * num_layers + layer;
    if (index >= events.size()) return nullptr;
    return &events[index];
  }
};

namespace detail {

inline constexpr std::array<char, 8> kTraceMagic{{'M', 'O', 'E', 'T', 'R', 'C', '1', '\0'}};
inline constexpr std::uint16_t kTraceVersion = 1;
inline constexpr std::uint32_t kMaxTraceEvents = 10'000'000;

inline bool valid_trace_shape(const Trace& trace, std::string* error = nullptr) {
  auto fail = [&](const char* message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (trace.num_layers == 0 || trace.num_layers > kMaxLayers || trace.num_experts == 0 ||
      trace.num_experts > kMaxExperts || trace.top_k == 0 ||
      trace.top_k > kMaxTopK || trace.top_k > trace.num_experts) {
    return fail("invalid trace dimensions");
  }
  const std::uint64_t expected = static_cast<std::uint64_t>(trace.token_count) * trace.num_layers;
  if (expected > kMaxTraceEvents || expected != trace.events.size()) {
    return fail("invalid trace event count");
  }
  for (std::size_t index = 0; index < trace.events.size(); ++index) {
    const RoutingEvent& event = trace.events[index];
    const TokenStep expected_token = static_cast<TokenStep>(index / trace.num_layers);
    const LayerId expected_layer = static_cast<LayerId>(index % trace.num_layers);
    if (event.layer >= trace.num_layers || event.token_step >= trace.token_count ||
        event.token_step != expected_token || event.layer != expected_layer ||
        event.expert_ids.size() != trace.top_k) {
      return fail("invalid trace event");
    }
    for (ExpertId expert : event.expert_ids) {
      if (expert >= trace.num_experts) return fail("expert id out of range");
    }
  }
  return true;
}

inline void write_u16(std::ostream& out, std::uint16_t value) {
  const char bytes[2] = {static_cast<char>(value & 0xffU),
                         static_cast<char>((value >> 8U) & 0xffU)};
  out.write(bytes, 2);
}

inline void write_u32(std::ostream& out, std::uint32_t value) {
  const char bytes[4] = {static_cast<char>(value & 0xffU),
                         static_cast<char>((value >> 8U) & 0xffU),
                         static_cast<char>((value >> 16U) & 0xffU),
                         static_cast<char>((value >> 24U) & 0xffU)};
  out.write(bytes, 4);
}

inline bool read_bytes(std::istream& in, char* bytes, std::size_t count) {
  in.read(bytes, static_cast<std::streamsize>(count));
  return in.good() && static_cast<std::size_t>(in.gcount()) == count;
}

inline bool read_u16(std::istream& in, std::uint16_t& value) {
  char bytes[2]{};
  if (!read_bytes(in, bytes, sizeof(bytes))) return false;
  value = static_cast<std::uint16_t>(static_cast<unsigned char>(bytes[0])) |
          (static_cast<std::uint16_t>(static_cast<unsigned char>(bytes[1])) << 8U);
  return true;
}

inline bool read_u32(std::istream& in, std::uint32_t& value) {
  char bytes[4]{};
  if (!read_bytes(in, bytes, sizeof(bytes))) return false;
  value = static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[0])) |
          (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[1])) << 8U) |
          (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[2])) << 16U) |
          (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[3])) << 24U);
  return true;
}

 #if MOE_LOOKAHEAD_HAS_AVX2
inline float horizontal_sum(__m256 value) {
  alignas(32) float parts[8];
  _mm256_store_ps(parts, value);
  float result = 0.0F;
  for (float part : parts) result += part;
  return result;
}
 #endif

inline float dot_product(const float* lhs, const float* rhs, std::size_t count) noexcept {
#if MOE_LOOKAHEAD_HAS_AVX2
  __m256 accumulator = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    accumulator = _mm256_add_ps(accumulator, _mm256_mul_ps(_mm256_loadu_ps(lhs + i),
                                                            _mm256_loadu_ps(rhs + i)));
  }
  float result = horizontal_sum(accumulator);
  for (; i < count; ++i) result += lhs[i] * rhs[i];
  return result;
#else
  float result = 0.0F;
  for (std::size_t i = 0; i < count; ++i) result += lhs[i] * rhs[i];
  return result;
#endif
}

}  // namespace detail

class TraceWriter {
 public:
  static bool write(std::ostream& out, const Trace& trace, std::string* error = nullptr) {
    if (!detail::valid_trace_shape(trace, error)) return false;
    out.write(detail::kTraceMagic.data(), static_cast<std::streamsize>(detail::kTraceMagic.size()));
    detail::write_u16(out, detail::kTraceVersion);
    detail::write_u16(out, trace.num_layers);
    detail::write_u16(out, trace.num_experts);
    detail::write_u16(out, trace.top_k);
    detail::write_u32(out, trace.token_count);
    for (const RoutingEvent& event : trace.events) {
      detail::write_u32(out, event.token_step);
      detail::write_u16(out, event.layer);
      for (ExpertId expert : event.expert_ids) detail::write_u16(out, expert);
    }
    if (!out.good()) {
      if (error != nullptr) *error = "trace write failed";
      return false;
    }
    return true;
  }

  static bool write_file(const std::string& path, const Trace& trace, std::string* error = nullptr) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
      if (error != nullptr) *error = "cannot open trace for writing";
      return false;
    }
    return write(out, trace, error);
  }
};

class TraceReader {
 public:
  static bool read(std::istream& in, Trace& trace, std::string* error = nullptr) {
    auto fail = [&](const char* message) {
      trace = Trace{};
      if (error != nullptr) *error = message;
      return false;
    };
    std::array<char, detail::kTraceMagic.size()> magic{};
    if (!detail::read_bytes(in, magic.data(), magic.size()) || magic != detail::kTraceMagic) {
      return fail("invalid trace magic");
    }
    std::uint16_t version = 0;
    if (!detail::read_u16(in, version) || version != detail::kTraceVersion) {
      return fail("unsupported trace version");
    }
    if (!detail::read_u16(in, trace.num_layers) || !detail::read_u16(in, trace.num_experts) ||
        !detail::read_u16(in, trace.top_k) || !detail::read_u32(in, trace.token_count)) {
      return fail("truncated trace header");
    }
    const std::uint64_t event_count = static_cast<std::uint64_t>(trace.num_layers) * trace.token_count;
    if (trace.num_layers == 0 || trace.num_layers > kMaxLayers || trace.num_experts == 0 ||
        trace.num_experts > kMaxExperts || trace.top_k == 0 ||
        trace.top_k > kMaxTopK || trace.top_k > trace.num_experts || event_count > detail::kMaxTraceEvents) {
      return fail("invalid trace header dimensions");
    }
    trace.events.clear();
    trace.events.resize(static_cast<std::size_t>(event_count));
    for (std::size_t i = 0; i < trace.events.size(); ++i) {
      RoutingEvent& event = trace.events[i];
      if (!detail::read_u32(in, event.token_step) || !detail::read_u16(in, event.layer)) {
        return fail("truncated trace event");
      }
      event.expert_ids.resize(trace.top_k);
      for (ExpertId& expert : event.expert_ids) {
        if (!detail::read_u16(in, expert)) return fail("truncated trace expert ids");
      }
      const TokenStep expected_token = static_cast<TokenStep>(i / trace.num_layers);
      const LayerId expected_layer = static_cast<LayerId>(i % trace.num_layers);
      if (event.token_step >= trace.token_count || event.layer >= trace.num_layers ||
          event.token_step != expected_token || event.layer != expected_layer) {
        return fail("trace event out of range");
      }
      for (ExpertId expert : event.expert_ids) {
        if (expert >= trace.num_experts) return fail("trace expert id out of range");
      }
    }
    return true;
  }

  static bool read_file(const std::string& path, Trace& trace, std::string* error = nullptr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      if (error != nullptr) *error = "cannot open trace for reading";
      return false;
    }
    return read(in, trace, error);
  }
};

struct SyntheticTraceConfig {
  std::uint32_t token_count = 512;
  std::uint16_t num_layers = 8;
  std::uint16_t num_experts = 384;
  std::uint16_t top_k = 6;
  std::uint32_t seed = 7;
  float correlation = 0.82F;
  float zipf_exponent = 1.15F;
};

class SyntheticTraceGenerator {
 public:
  static Trace generate(const SyntheticTraceConfig& config) {
    Trace trace;
    trace.num_layers = config.num_layers;
    trace.num_experts = config.num_experts;
    trace.top_k = config.top_k;
    trace.token_count = config.token_count;
    if (config.num_layers == 0 || config.num_layers > kMaxLayers || config.num_experts == 0 ||
        config.num_experts > kMaxExperts || config.top_k == 0 ||
        config.top_k > kMaxTopK || config.top_k > config.num_experts) {
      return trace;
    }
    trace.events.reserve(static_cast<std::size_t>(config.token_count) * config.num_layers);
    std::vector<float> zipf(config.num_experts);
    float total = 0.0F;
    for (std::uint16_t i = 0; i < config.num_experts; ++i) {
      zipf[i] = 1.0F / std::pow(static_cast<float>(i + 1), std::max(0.1F, config.zipf_exponent));
      total += zipf[i];
    }
    for (float& value : zipf) value /= total;

    std::mt19937 rng(config.seed);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_int_distribution<std::uint16_t> expert_random(0, static_cast<std::uint16_t>(config.num_experts - 1));
    std::vector<float> cumulative(config.num_experts);
    float running = 0.0F;
    for (std::size_t i = 0; i < zipf.size(); ++i) {
      running += zipf[i];
      cumulative[i] = running;
    }
    auto sample_zipf = [&]() -> ExpertId {
      const float draw = unit(rng);
      const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), draw);
      return static_cast<ExpertId>(std::min<std::size_t>(
          static_cast<std::size_t>(std::distance(cumulative.begin(), it)), config.num_experts - 1));
    };

    for (TokenStep token = 0; token < config.token_count; ++token) {
      ExpertId previous = sample_zipf();
      for (LayerId layer = 0; layer < config.num_layers; ++layer) {
        ExpertId primary = previous;
        if (layer == 0 || unit(rng) > std::clamp(config.correlation, 0.0F, 1.0F)) {
          primary = sample_zipf();
        } else {
          const int drift = static_cast<int>(expert_random(rng) % 7U) - 3;
          const int candidate = static_cast<int>(previous) + drift;
          primary = static_cast<ExpertId>(std::clamp(candidate, 0, static_cast<int>(config.num_experts) - 1));
        }
        RoutingEvent event;
        event.token_step = token;
        event.layer = layer;
        event.expert_ids.reserve(config.top_k);
        for (std::uint16_t rank = 0; rank < config.top_k; ++rank) {
          const std::uint16_t offset = static_cast<std::uint16_t>(rank * 13U + (layer % 3U));
          ExpertId expert = static_cast<ExpertId>((static_cast<std::uint32_t>(primary) + offset) % config.num_experts);
          if (std::find(event.expert_ids.begin(), event.expert_ids.end(), expert) != event.expert_ids.end()) {
            expert = static_cast<ExpertId>((static_cast<std::uint32_t>(expert) + rank + 1U) % config.num_experts);
          }
          event.expert_ids.push_back(expert);
        }
        previous = primary;
        trace.events.push_back(std::move(event));
      }
    }
    return trace;
  }
};

class LowRankRouter {
 public:
  LowRankRouter() = default;
  LowRankRouter(std::size_t hidden_dim, std::size_t rank, std::size_t experts)
      : hidden_dim_(hidden_dim), rank_(rank), experts_(experts),
        u_(hidden_dim * rank, 0.0F), v_(experts * rank, 0.0F), bias_(experts, 0.0F), scratch_(rank, 0.0F) {}

  [[nodiscard]] std::size_t hidden_dim() const noexcept { return hidden_dim_; }
  [[nodiscard]] std::size_t rank() const noexcept { return rank_; }
  [[nodiscard]] std::size_t experts() const noexcept { return experts_; }

  void set_u(std::size_t hidden, std::size_t factor, float value) noexcept {
    if (hidden < hidden_dim_ && factor < rank_) u_[hidden * rank_ + factor] = value;
  }
  void set_v(std::size_t expert, std::size_t factor, float value) noexcept {
    if (expert < experts_ && factor < rank_) v_[expert * rank_ + factor] = value;
  }
  void set_bias(std::size_t expert, float value) noexcept {
    if (expert < experts_) bias_[expert] = value;
  }
  [[nodiscard]] float u(std::size_t hidden, std::size_t factor) const noexcept {
    return (hidden < hidden_dim_ && factor < rank_) ? u_[hidden * rank_ + factor] : 0.0F;
  }
  [[nodiscard]] float v(std::size_t expert, std::size_t factor) const noexcept {
    return (expert < experts_ && factor < rank_) ? v_[expert * rank_ + factor] : 0.0F;
  }

  void score(std::span<const float> hidden, std::span<float> scores) const noexcept {
    if (scores.size() < experts_ || hidden_dim_ == 0 || rank_ == 0) return;
    float norm = 0.0F;
    const std::size_t count = std::min(hidden.size(), hidden_dim_);
    for (std::size_t i = 0; i < count; ++i) norm += hidden[i] * hidden[i];
    norm = 1.0F / std::sqrt(std::max(norm, 1.0e-12F));
    for (std::size_t factor = 0; factor < rank_; ++factor) {
      float value = 0.0F;
      for (std::size_t i = 0; i < count; ++i) value += hidden[i] * u_[i * rank_ + factor];
      scratch_[factor] = value * norm;
    }
    for (std::size_t expert = 0; expert < experts_; ++expert) {
      scores[expert] = bias_[expert] + detail::dot_product(scratch_.data(), v_.data() + expert * rank_, rank_);
    }
  }

  [[nodiscard]] std::vector<float>& mutable_u() noexcept { return u_; }
  [[nodiscard]] std::vector<float>& mutable_v() noexcept { return v_; }

 private:
  std::size_t hidden_dim_ = 0;
  std::size_t rank_ = 0;
  std::size_t experts_ = 0;
  std::vector<float> u_;
  std::vector<float> v_;
  std::vector<float> bias_;
  mutable std::vector<float> scratch_;
};

struct PredictorConfig {
  std::uint16_t num_layers = 8;
  std::uint16_t num_experts = 384;
  std::uint16_t top_k = 6;
  std::uint16_t hidden_dim = 64;
  std::uint16_t low_rank = 24;
  std::uint8_t max_lookahead = 3;
  std::uint8_t markov_capacity = static_cast<std::uint8_t>(kDefaultMarkovCapacity);
  float markov_decay = 0.96F;
  float update_rate = 0.30F;
  float low_rank_weight = 0.22F;
  std::array<float, kMaxLookahead> markov_weights{{0.78F, 0.52F, 0.34F}};
  std::array<float, kMaxLookahead> hot_rank_weights{{0.72F, 0.58F, 0.44F}};
  std::array<float, kMaxLookahead> cold_rank_weights{{1.48F, 1.68F, 1.84F}};
};

struct Prediction {
  ExpertId expert = 0;
  float score = -std::numeric_limits<float>::infinity();
  float probability = 0.0F;
  std::uint8_t rank_hint = 0;
};

struct TransitionEntry {
  ExpertId expert = 0;
  float weight = 0.0F;
  std::uint8_t target_rank = 0;
  bool valid = false;
};

class LookaheadMarkovPredictor {
 public:
  explicit LookaheadMarkovPredictor(const PredictorConfig& config)
      : config_(sanitize(config)), router_(config_.hidden_dim, config_.low_rank, config_.num_experts),
        transitions_(static_cast<std::size_t>(config_.num_layers) * kMaxLookahead * config_.num_experts * config_.markov_capacity),
        score_scratch_(config_.num_experts, 0.0F), markov_scratch_(config_.num_experts, 0.0F),
        rank_scratch_(config_.num_experts, 0), selected_scratch_(config_.num_experts) {}

  [[nodiscard]] const PredictorConfig& config() const noexcept { return config_; }
  [[nodiscard]] LowRankRouter& router() noexcept { return router_; }
  [[nodiscard]] const LowRankRouter& router() const noexcept { return router_; }

  void reset() noexcept {
    std::fill(transitions_.begin(), transitions_.end(), TransitionEntry{});
    std::fill(score_scratch_.begin(), score_scratch_.end(), 0.0F);
    std::fill(markov_scratch_.begin(), markov_scratch_.end(), 0.0F);
  }

  void update(LayerId source_layer, std::span<const ExpertId> source_top,
              std::span<const ExpertId> target_top, std::size_t distance) noexcept {
    if (distance == 0 || distance > config_.max_lookahead || source_layer >= config_.num_layers ||
        target_top.empty()) return;
    const std::size_t offset = transition_offset(source_layer, distance);
    const float decay = std::clamp(config_.markov_decay, 0.0F, 1.0F);
    for (std::size_t source_rank = 0; source_rank < source_top.size() && source_rank < config_.top_k; ++source_rank) {
      const ExpertId source = source_top[source_rank];
      if (source >= config_.num_experts) continue;
      TransitionEntry* entries = transitions_.data() + offset + static_cast<std::size_t>(source) * config_.markov_capacity;
      for (std::size_t slot = 0; slot < config_.markov_capacity; ++slot) entries[slot].weight *= decay;
      for (std::size_t target_rank = 0; target_rank < target_top.size() && target_rank < config_.top_k; ++target_rank) {
        const ExpertId target = target_top[target_rank];
        if (target >= config_.num_experts) continue;
        std::size_t slot = find_slot(entries, target);
        if (slot == config_.markov_capacity) slot = replacement_slot(entries);
        TransitionEntry& entry = entries[slot];
        if (!entry.valid || entry.expert != target) {
          entry = TransitionEntry{target, 0.0F, static_cast<std::uint8_t>(target_rank), true};
        }
        const float rank_scale = 1.0F / static_cast<float>(target_rank + 1U);
        entry.weight += std::max(0.0F, config_.update_rate) * rank_scale;
        entry.target_rank = static_cast<std::uint8_t>(target_rank);
      }
      normalize_entries(entries);
    }
  }

  void train(const Trace& trace) noexcept {
    if (trace.num_layers != config_.num_layers || trace.num_experts != config_.num_experts ||
        trace.top_k != config_.top_k) return;
    for (TokenStep token = 0; token < trace.token_count; ++token) {
      for (LayerId layer = 0; layer < trace.num_layers; ++layer) {
        const RoutingEvent* source = trace.event_at(token, layer);
        if (source == nullptr) continue;
        for (std::size_t distance = 1; distance <= config_.max_lookahead; ++distance) {
          const std::uint32_t target_layer = static_cast<std::uint32_t>(layer) + distance;
          if (target_layer >= trace.num_layers) break;
          const RoutingEvent* target = trace.event_at(token, static_cast<LayerId>(target_layer));
          if (target != nullptr) update(layer, source->expert_ids, target->expert_ids, distance);
        }
      }
    }
  }

  [[nodiscard]] std::size_t predict(LayerId source_layer, std::span<const float> hidden,
                                    std::span<const ExpertId> source_top,
                                    std::span<Prediction> output) noexcept {
    if (source_layer >= config_.num_layers || output.empty()) return 0;
    router_.score(hidden, score_scratch_);
    std::fill(markov_scratch_.begin(), markov_scratch_.end(), 0.0F);
    std::fill(rank_scratch_.begin(), rank_scratch_.end(), 255);
    const std::size_t max_distance = std::min<std::size_t>(config_.max_lookahead, config_.num_layers - source_layer - 1U);
    for (std::size_t distance = 1; distance <= max_distance; ++distance) {
      const float distance_weight = config_.markov_weights[distance - 1U];
      const std::size_t offset = transition_offset(source_layer, distance);
      for (std::size_t source_rank = 0; source_rank < source_top.size() && source_rank < config_.top_k; ++source_rank) {
        const ExpertId source = source_top[source_rank];
        if (source >= config_.num_experts) continue;
        const TransitionEntry* entries = transitions_.data() + offset + static_cast<std::size_t>(source) * config_.markov_capacity;
        for (std::size_t slot = 0; slot < config_.markov_capacity; ++slot) {
          const TransitionEntry& entry = entries[slot];
          if (!entry.valid || entry.expert >= config_.num_experts) continue;
          const float rank_weight = entry.target_rank <= 3U ? config_.hot_rank_weights[distance - 1U]
                                                            : config_.cold_rank_weights[distance - 1U];
          const float source_weight = 1.0F / static_cast<float>(source_rank + 1U);
          markov_scratch_[entry.expert] += distance_weight * rank_weight * source_weight * entry.weight;
          rank_scratch_[entry.expert] = std::min(rank_scratch_[entry.expert], entry.target_rank);
        }
      }
    }
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
      score_scratch_[expert] = config_.low_rank_weight * score_scratch_[expert] + markov_scratch_[expert];
      max_score = std::max(max_score, score_scratch_[expert]);
      selected_scratch_[expert] = Prediction{static_cast<ExpertId>(expert), score_scratch_[expert], 0.0F,
                                            static_cast<std::uint8_t>(rank_scratch_[expert] == 255 ? 0 : rank_scratch_[expert])};
    }
    const std::size_t count = std::min(output.size(), static_cast<std::size_t>(config_.top_k));
    for (std::size_t out_index = 0; out_index < count; ++out_index) {
      std::size_t best = out_index;
      for (std::size_t candidate = out_index + 1U; candidate < config_.num_experts; ++candidate) {
        if (selected_scratch_[candidate].score > selected_scratch_[best].score) best = candidate;
      }
      std::swap(selected_scratch_[out_index], selected_scratch_[best]);
      output[out_index] = selected_scratch_[out_index];
      output[out_index].probability = std::exp(std::clamp(output[out_index].score - max_score, -30.0F, 0.0F));
    }
    float probability_total = 0.0F;
    for (std::size_t i = 0; i < count; ++i) probability_total += output[i].probability;
    if (probability_total > 0.0F) {
      for (std::size_t i = 0; i < count; ++i) output[i].probability /= probability_total;
    }
    return count;
  }

  [[nodiscard]] std::size_t predict_top_k(LayerId source_layer, std::span<const float> hidden,
                                          std::span<const ExpertId> source_top,
                                          std::span<ExpertId> output) noexcept {
    const std::size_t count = std::min(output.size(), static_cast<std::size_t>(config_.top_k));
    const std::size_t predicted = predict(source_layer, hidden, source_top,
                                          std::span<Prediction>(selected_scratch_.data(), count));
    for (std::size_t i = 0; i < predicted; ++i) output[i] = selected_scratch_[i].expert;
    return predicted;
  }

  [[nodiscard]] const std::vector<TransitionEntry>& transition_storage() const noexcept { return transitions_; }

 private:
  static PredictorConfig sanitize(PredictorConfig config) noexcept {
    config.num_layers = std::clamp<std::uint16_t>(config.num_layers, 1, static_cast<std::uint16_t>(kMaxLayers));
    config.num_experts = std::clamp<std::uint16_t>(config.num_experts, 1, static_cast<std::uint16_t>(kMaxExperts));
    config.top_k = std::clamp<std::uint16_t>(config.top_k, 1, static_cast<std::uint16_t>(kMaxTopK));
    config.top_k = std::min(config.top_k, config.num_experts);
    config.hidden_dim = std::max<std::uint16_t>(config.hidden_dim, 1);
    config.low_rank = std::max<std::uint16_t>(config.low_rank, 1);
    config.max_lookahead = static_cast<std::uint8_t>(std::clamp<std::uint8_t>(config.max_lookahead, 1, kMaxLookahead));
    config.markov_capacity = static_cast<std::uint8_t>(std::clamp<std::uint8_t>(config.markov_capacity, 1, 32));
    return config;
  }

  [[nodiscard]] std::size_t transition_offset(LayerId layer, std::size_t distance) const noexcept {
    return (static_cast<std::size_t>(layer) * kMaxLookahead + distance - 1U) *
           static_cast<std::size_t>(config_.num_experts) * config_.markov_capacity;
  }

  [[nodiscard]] std::size_t find_slot(const TransitionEntry* entries, ExpertId expert) const noexcept {
    for (std::size_t slot = 0; slot < config_.markov_capacity; ++slot) {
      if (entries[slot].valid && entries[slot].expert == expert) return slot;
    }
    return config_.markov_capacity;
  }

  [[nodiscard]] std::size_t replacement_slot(const TransitionEntry* entries) const noexcept {
    std::size_t slot = 0;
    float minimum = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < config_.markov_capacity; ++i) {
      if (!entries[i].valid) return i;
      if (entries[i].weight < minimum) {
        minimum = entries[i].weight;
        slot = i;
      }
    }
    return slot;
  }

  void normalize_entries(TransitionEntry* entries) const noexcept {
    float total = 0.0F;
    for (std::size_t slot = 0; slot < config_.markov_capacity; ++slot) {
      if (entries[slot].valid) total += std::max(0.0F, entries[slot].weight);
    }
    if (total > 0.0F) {
      for (std::size_t slot = 0; slot < config_.markov_capacity; ++slot) {
        if (entries[slot].valid) entries[slot].weight /= total;
      }
    }
  }

  PredictorConfig config_;
  LowRankRouter router_;
  std::vector<TransitionEntry> transitions_;
  std::vector<float> score_scratch_;
  std::vector<float> markov_scratch_;
  std::vector<std::uint8_t> rank_scratch_;
  std::vector<Prediction> selected_scratch_;
};

inline float recall_at_k(std::span<const ExpertId> expected, std::span<const Prediction> predicted) noexcept {
  if (expected.empty()) return 0.0F;
  std::size_t hits = 0;
  for (ExpertId expert : expected) {
    for (const Prediction& candidate : predicted) {
      if (candidate.expert == expert) {
        ++hits;
        break;
      }
    }
  }
  return static_cast<float>(hits) / static_cast<float>(expected.size());
}

inline bool is_cold_tail_rank(std::uint8_t rank) noexcept { return rank >= 4U && rank <= 5U; }

}  // namespace moe
