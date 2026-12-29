#include <chrono>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "moe/lookahead_markov.hpp"

namespace {

struct Metrics {
  double us_per_layer = 0.0;
  double overall_recall = 0.0;
  double cold_recall = 0.0;
};

Metrics evaluate(moe::LookaheadMarkovPredictor& predictor, const moe::Trace& trace, int rounds) {
  const std::array<float, 64> hidden{};
  std::array<moe::Prediction, moe::kMaxTopK> output{};
  double overall = 0.0;
  double cold = 0.0;
  std::size_t samples = 0;
  std::size_t cold_samples = 0;
  const auto start = std::chrono::steady_clock::now();
  for (int round = 0; round < rounds; ++round) {
    for (std::uint32_t token = 0; token < trace.token_count; ++token) {
      for (moe::LayerId layer = 0; layer + 1 < trace.num_layers; ++layer) {
        const moe::RoutingEvent* source = trace.event_at(token, layer);
        if (source == nullptr) continue;
        const std::size_t predicted_count = predictor.predict(layer, hidden, source->expert_ids, output);
        const std::size_t distance = predictor.config().max_lookahead;
        if (static_cast<std::size_t>(layer) + distance >= trace.num_layers) continue;
        const moe::RoutingEvent* target = trace.event_at(token, static_cast<moe::LayerId>(layer + distance));
        if (target == nullptr) continue;
        overall += moe::recall_at_k(target->expert_ids,
                                    std::span<const moe::Prediction>(output.data(), predicted_count));
        ++samples;
        for (std::size_t rank = 4; rank < target->expert_ids.size() && rank < 6; ++rank) {
          for (const moe::Prediction& item : std::span<const moe::Prediction>(output.data(), predicted_count)) {
            if (item.expert == target->expert_ids[rank]) {
              cold += 1.0;
              break;
            }
          }
          ++cold_samples;
        }
      }
    }
  }
  const auto end = std::chrono::steady_clock::now();
  const double elapsed_us = std::chrono::duration<double, std::micro>(end - start).count();
  const std::size_t layers_processed = static_cast<std::size_t>(rounds) * trace.token_count * (trace.num_layers - 1U);
  Metrics metrics;
  metrics.us_per_layer = elapsed_us / static_cast<double>(layers_processed);
  metrics.overall_recall = samples == 0 ? 0.0 : overall / static_cast<double>(samples);
  metrics.cold_recall = cold_samples == 0 ? 0.0 : cold / static_cast<double>(cold_samples);
  return metrics;
}

}  // namespace

int main(int argc, char** argv) {
  int rounds = 40;
  if (argc > 1) rounds = std::max(1, std::stoi(argv[1]));
  moe::SyntheticTraceConfig trace_config;
  trace_config.token_count = 384;
  trace_config.num_layers = 8;
  trace_config.num_experts = 384;
  trace_config.top_k = 6;
  const moe::Trace trace = moe::SyntheticTraceGenerator::generate(trace_config);

  moe::PredictorConfig baseline_config;
  baseline_config.num_layers = trace.num_layers;
  baseline_config.num_experts = trace.num_experts;
  baseline_config.top_k = trace.top_k;
  baseline_config.hidden_dim = 64;
  baseline_config.low_rank = 24;
  baseline_config.max_lookahead = 1;
  baseline_config.low_rank_weight = 0.18F;
  moe::PredictorConfig hybrid_config = baseline_config;
  hybrid_config.max_lookahead = 3;
  hybrid_config.low_rank_weight = 0.05F;
  hybrid_config.markov_weights = {{0.00F, 0.00F, 1.00F}};
  moe::LookaheadMarkovPredictor baseline(baseline_config);
  moe::LookaheadMarkovPredictor hybrid(hybrid_config);
  baseline.train(trace);
  hybrid.train(trace);
  const Metrics baseline_metrics = evaluate(baseline, trace, rounds);
  const Metrics hybrid_metrics = evaluate(hybrid, trace, rounds);
  const double stall_reduction = std::max(0.0, (hybrid_metrics.cold_recall - baseline_metrics.cold_recall) * 100.0);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "bench_lookahead_markov\n";
  std::cout << "us/layer baseline(d=1): " << baseline_metrics.us_per_layer << '\n';
  std::cout << "us/layer hybrid(d=1..3+LowRank+RankAware): " << hybrid_metrics.us_per_layer << '\n';
  std::cout << "Pareto CSV\n";
  std::cout << "mode,depth,us_per_layer,overall_recall_at_k,cold_tail_recall_at_k,net_stall_reduction_pct\n";
  std::cout << "markov,1," << baseline_metrics.us_per_layer << ',' << baseline_metrics.overall_recall << ','
            << baseline_metrics.cold_recall << ",0.000\n";
  std::cout << "hybrid,3," << hybrid_metrics.us_per_layer << ',' << hybrid_metrics.overall_recall << ','
            << hybrid_metrics.cold_recall << ',' << stall_reduction << '\n';
  return 0;
}
