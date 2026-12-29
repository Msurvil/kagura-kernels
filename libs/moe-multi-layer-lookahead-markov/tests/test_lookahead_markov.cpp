#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "moe/lookahead_markov.hpp"

namespace {

std::atomic<std::size_t> g_allocations{0};

void* allocate_or_throw(std::size_t size) {
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}

}  // namespace

void* operator new(std::size_t size) {
  ++g_allocations;
  return allocate_or_throw(size);
}
void* operator new[](std::size_t size) {
  ++g_allocations;
  return allocate_or_throw(size);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

using moe::ExpertId;

moe::Trace make_trace() {
  moe::Trace trace;
  trace.num_layers = 4;
  trace.num_experts = 256;
  trace.top_k = 6;
  trace.token_count = 40;
  trace.events.reserve(static_cast<std::size_t>(trace.num_layers) * trace.token_count);
  for (std::uint32_t token = 0; token < trace.token_count; ++token) {
    for (std::uint16_t layer = 0; layer < trace.num_layers; ++layer) {
      moe::RoutingEvent event;
      event.token_step = token;
      event.layer = layer;
      const ExpertId base = static_cast<ExpertId>((token * 17U + layer * 31U) % 200U);
      for (std::uint16_t rank = 0; rank < trace.top_k; ++rank) {
        event.expert_ids.push_back(static_cast<ExpertId>(base + rank));
      }
      trace.events.push_back(std::move(event));
    }
  }
  return trace;
}

moe::PredictorConfig base_config() {
  moe::PredictorConfig config;
  config.num_layers = 4;
  config.num_experts = 256;
  config.top_k = 6;
  config.hidden_dim = 8;
  config.low_rank = 4;
  config.low_rank_weight = 0.0F;
  config.markov_capacity = 8;
  config.update_rate = 1.0F;
  config.markov_decay = 0.98F;
  return config;
}

bool contains(std::span<const moe::Prediction> predictions, ExpertId expert) {
  for (const moe::Prediction& prediction : predictions) {
    if (prediction.expert == expert) return true;
  }
  return false;
}

bool test_trace_round_trip() {
  const moe::Trace original = make_trace();
  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  std::string error;
  if (!moe::TraceWriter::write(stream, original, &error)) return false;
  stream.seekg(0);
  moe::Trace decoded;
  if (!moe::TraceReader::read(stream, decoded, &error)) return false;
  if (decoded.num_layers != original.num_layers || decoded.num_experts != original.num_experts ||
      decoded.top_k != original.top_k || decoded.token_count != original.token_count ||
      decoded.events.size() != original.events.size()) return false;
  return decoded.events[17].expert_ids == original.events[17].expert_ids;
}

bool test_corrupt_header_rejection() {
  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  stream.write("BADTRACE", 8);
  stream.seekg(0);
  moe::Trace decoded;
  return !moe::TraceReader::read(stream, decoded);
}

bool test_low_rank_projection_parity() {
  moe::LowRankRouter router(3, 2, 3);
  router.set_u(0, 0, 1.0F);
  router.set_u(1, 0, 2.0F);
  router.set_u(2, 0, -1.0F);
  router.set_u(0, 1, -0.5F);
  router.set_u(1, 1, 0.25F);
  router.set_u(2, 1, 1.5F);
  router.set_v(0, 0, 0.5F);
  router.set_v(0, 1, 2.0F);
  router.set_v(1, 0, -1.0F);
  router.set_v(1, 1, 0.25F);
  router.set_v(2, 0, 0.75F);
  router.set_v(2, 1, -0.5F);
  router.set_bias(1, 0.125F);
  const std::array<float, 3> hidden{{2.0F, -1.0F, 0.5F}};
  std::array<float, 3> scores{};
  router.score(hidden, scores);
  float norm = 0.0F;
  for (float value : hidden) norm += value * value;
  norm = std::sqrt(norm);
  std::array<float, 2> reduced{{(2.0F * 1.0F - 1.0F * 2.0F + 0.5F * -1.0F) / norm,
                               (2.0F * -0.5F - 1.0F * 0.25F + 0.5F * 1.5F) / norm}};
  const std::array<float, 3> expected{{reduced[0] * 0.5F + reduced[1] * 2.0F,
                                       reduced[0] * -1.0F + reduced[1] * 0.25F + 0.125F,
                                       reduced[0] * 0.75F + reduced[1] * -0.5F}};
  for (std::size_t i = 0; i < scores.size(); ++i) {
    if (std::fabs(scores[i] - expected[i]) > 1.0e-5F) return false;
  }
  return true;
}

moe::Trace make_multihop_trace() {
  moe::Trace trace;
  trace.num_layers = 4;
  trace.num_experts = 256;
  trace.top_k = 6;
  trace.token_count = 80;
  for (std::uint32_t token = 0; token < trace.token_count; ++token) {
    const std::array<ExpertId, 4> bases{{0, 10, 20, 100}};
    for (std::uint16_t layer = 0; layer < trace.num_layers; ++layer) {
      moe::RoutingEvent event;
      event.token_step = token;
      event.layer = layer;
      for (std::uint16_t rank = 0; rank < trace.top_k; ++rank) {
        event.expert_ids.push_back(static_cast<ExpertId>(bases[layer] + rank));
      }
      trace.events.push_back(std::move(event));
    }
  }
  return trace;
}

bool test_multi_hop_accuracy() {
  const moe::Trace trace = make_multihop_trace();
  moe::PredictorConfig one_config = base_config();
  one_config.max_lookahead = 1;
  moe::PredictorConfig three_config = one_config;
  three_config.max_lookahead = 3;
  one_config.markov_weights = {{1.0F, 0.0F, 0.0F}};
  three_config.markov_weights = {{0.0F, 0.0F, 1.0F}};
  moe::LookaheadMarkovPredictor one(one_config);
  moe::LookaheadMarkovPredictor three(three_config);
  one.train(trace);
  three.train(trace);
  const std::array<float, 8> hidden{};
  const auto* source = trace.event_at(0, 0);
  const auto* expected = trace.event_at(0, 3);
  std::array<moe::Prediction, 6> one_prediction{};
  std::array<moe::Prediction, 6> three_prediction{};
  (void)one.predict(0, hidden, source->expert_ids, one_prediction);
  (void)three.predict(0, hidden, source->expert_ids, three_prediction);
  return moe::recall_at_k(expected->expert_ids, three_prediction) >
         moe::recall_at_k(expected->expert_ids, one_prediction) + 0.5F;
}

bool test_rank_aware_cold_tail_recall() {
  moe::PredictorConfig rank_config = base_config();
  rank_config.low_rank_weight = 1.0F;
  rank_config.markov_weights = {{0.25F, 0.0F, 0.0F}};
  rank_config.hot_rank_weights = {{0.45F, 0.0F, 0.0F}};
  rank_config.cold_rank_weights = {{100.0F, 0.0F, 0.0F}};
  moe::PredictorConfig plain_config = rank_config;
  plain_config.cold_rank_weights = plain_config.hot_rank_weights;
  moe::LookaheadMarkovPredictor rank_aware(rank_config);
  moe::LookaheadMarkovPredictor plain(plain_config);
  for (int repetition = 0; repetition < 20; ++repetition) {
    const std::array<ExpertId, 6> source{{0, 1, 2, 3, 4, 5}};
    const std::array<ExpertId, 6> target{{100, 101, 102, 103, 104, 105}};
    rank_aware.update(0, source, target, 1);
    plain.update(0, source, target, 1);
  }
  rank_aware.router().set_bias(100, 4.0F);
  rank_aware.router().set_bias(101, 4.0F);
  rank_aware.router().set_bias(102, 4.0F);
  rank_aware.router().set_bias(103, 4.0F);
  plain.router().set_bias(100, 4.0F);
  plain.router().set_bias(101, 4.0F);
  plain.router().set_bias(102, 4.0F);
  plain.router().set_bias(103, 4.0F);
  rank_aware.router().set_bias(110, 4.0F);
  rank_aware.router().set_bias(111, 4.0F);
  rank_aware.router().set_bias(112, 4.0F);
  rank_aware.router().set_bias(113, 4.0F);
  plain.router().set_bias(110, 4.0F);
  plain.router().set_bias(111, 4.0F);
  plain.router().set_bias(112, 4.0F);
  plain.router().set_bias(113, 4.0F);
  const std::array<float, 8> hidden{};
  const std::array<ExpertId, 6> source{{0, 1, 2, 3, 4, 5}};
  const std::array<ExpertId, 2> cold{{104, 105}};
  std::array<moe::Prediction, 6> rank_prediction{};
  std::array<moe::Prediction, 6> plain_prediction{};
  (void)rank_aware.predict(0, hidden, source, rank_prediction);
  (void)plain.predict(0, hidden, source, plain_prediction);
  std::size_t rank_hits = 0;
  std::size_t plain_hits = 0;
  for (ExpertId expert : cold) {
    rank_hits += contains(rank_prediction, expert) ? 1U : 0U;
    plain_hits += contains(plain_prediction, expert) ? 1U : 0U;
  }
  return rank_hits > plain_hits;
}

bool test_online_regime_shift() {
  moe::PredictorConfig config = base_config();
  config.markov_decay = 0.70F;
  config.update_rate = 1.0F;
  moe::LookaheadMarkovPredictor predictor(config);
  const std::array<ExpertId, 6> source{{0, 1, 2, 3, 4, 5}};
  const std::array<ExpertId, 6> old_target{{20, 21, 22, 23, 24, 25}};
  const std::array<ExpertId, 6> new_target{{180, 181, 182, 183, 184, 185}};
  for (int i = 0; i < 30; ++i) predictor.update(0, source, old_target, 1);
  for (int i = 0; i < 60; ++i) predictor.update(0, source, new_target, 1);
  const std::array<float, 8> hidden{};
  std::array<moe::Prediction, 6> prediction{};
  (void)predictor.predict(0, hidden, source, prediction);
  std::size_t new_hits = 0;
  for (const moe::Prediction& item : prediction) {
    if (item.expert >= 180 && item.expert <= 185) ++new_hits;
  }
  return new_hits >= 4;
}

bool test_zero_allocation_hot_path() {
  moe::PredictorConfig config = base_config();
  moe::LookaheadMarkovPredictor predictor(config);
  const std::array<ExpertId, 6> source{{0, 1, 2, 3, 4, 5}};
  const std::array<float, 8> hidden{};
  std::array<moe::Prediction, 6> output{};
  predictor.update(0, source, source, 1);
  g_allocations.store(0);
  for (int i = 0; i < 2000; ++i) (void)predictor.predict(0, hidden, source, output);
  return g_allocations.load() == 0;
}

bool test_predictor_bounds_and_reuse() {
  moe::PredictorConfig config = base_config();
  config.num_layers = 2;
  moe::LookaheadMarkovPredictor predictor(config);
  const std::array<float, 8> hidden{};
  const std::array<ExpertId, 6> source{{0, 1, 2, 3, 4, 5}};
  std::array<moe::Prediction, 2> output{};
  if (predictor.predict(99, hidden, source, output) != 0) return false;
  if (predictor.predict(1, hidden, source, output) != 2) return false;
  predictor.reset();
  for (const moe::TransitionEntry& entry : predictor.transition_storage()) {
    if (entry.valid || entry.weight != 0.0F) return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: test_lookahead_markov <test-name>\n";
    return 2;
  }
  const std::string name(argv[1]);
  bool passed = false;
  if (name == "trace_round_trip") passed = test_trace_round_trip();
  else if (name == "corrupt_header_rejection") passed = test_corrupt_header_rejection();
  else if (name == "low_rank_projection_parity") passed = test_low_rank_projection_parity();
  else if (name == "multi_hop_accuracy") passed = test_multi_hop_accuracy();
  else if (name == "rank_aware_cold_tail_recall") passed = test_rank_aware_cold_tail_recall();
  else if (name == "online_regime_shift") passed = test_online_regime_shift();
  else if (name == "zero_allocation_hot_path") passed = test_zero_allocation_hot_path();
  else if (name == "predictor_bounds_and_reuse") passed = test_predictor_bounds_and_reuse();
  else {
    std::cerr << "unknown test: " << name << '\n';
    return 2;
  }
  std::cout << name << ": " << (passed ? "PASS" : "FAIL") << '\n';
  return passed ? 0 : 1;
}
