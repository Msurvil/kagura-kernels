#include "tier_m5/union_prefetch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <vector>

namespace {

using tier_m5::ExpertSpec;
using tier_m5::EvaluationMetrics;
using tier_m5::PredictionHorizon;
using tier_m5::RoutingChoice;
using tier_m5::TokenRouting;
using tier_m5::TransitionEntry;
using tier_m5::TransitionModel;
using tier_m5::UnionPrefetchScheduler;

std::size_t deduplicate_and_budget(std::span<const std::uint32_t> ids,
                                   std::span<const std::uint8_t> resident,
                                   std::span<const ExpertSpec> specs,
                                   std::uint64_t budget,
                                   std::span<std::uint32_t> output) {
  std::size_t count = 0;
  std::uint64_t bytes = 0;
  for (const std::uint32_t id : ids) {
    if (id >= specs.size() || (!resident.empty() && resident[id] != 0)) {
      continue;
    }
    bool duplicate = false;
    for (std::size_t i = 0; i < count; ++i) {
      duplicate = duplicate || output[i] == id;
    }
    if (duplicate || specs[id].size_bytes > budget - bytes) {
      continue;
    }
    output[count++] = id;
    bytes += specs[id].size_bytes;
  }
  return count;
}

}  // namespace

int main() {
  using namespace tier_m5;
  constexpr std::size_t expert_count = 32;
  constexpr std::size_t iterations = 240;
  constexpr std::array<std::size_t, 5> token_counts = {1, 2, 4, 5, 8};
  constexpr std::array<std::uint64_t, 4> budgets = {128, 256, 512, 1024};

  TransitionModel model(expert_count, 4);
  for (std::uint32_t current = 0; current < expert_count; ++current) {
    const TransitionEntry row[] = {
        {static_cast<std::uint32_t>((current + 1U) % expert_count), 0.52F},
        {static_cast<std::uint32_t>((current + 5U) % expert_count), 0.25F},
        {static_cast<std::uint32_t>((current + 11U) % expert_count), 0.15F},
        {static_cast<std::uint32_t>((current + 17U) % expert_count), 0.08F},
    };
    model.set_row(current, PredictionHorizon::one_step, row);
  }
  std::array<ExpertSpec, expert_count> specs{};
  std::array<std::uint8_t, expert_count> resident{};
  for (std::size_t i = 0; i < expert_count; ++i) {
    specs[i] = {32U + static_cast<std::uint64_t>((i * 13U) % 5U) * 16U,
                0.8F + static_cast<float>(i % 7U) * 0.1F};
    resident[i] = static_cast<std::uint8_t>((i % 9U) == 0U);
  }

  std::ofstream csv("union_prefetch_pareto.csv", std::ios::trunc);
  csv << "M,budget_bytes,naive_hit_rate,union_hit_rate,hit_rate_gain,"
         "naive_precision,union_precision,naive_recall,union_recall,"
         "naive_wasted_bytes_ratio,union_wasted_bytes_ratio,latency_us_per_layer\n";

  std::cout << std::fixed << std::setprecision(4);
  for (const std::size_t token_count : token_counts) {
    UnionPrefetchScheduler scheduler(expert_count, 8);
    for (const std::uint64_t budget : budgets) {
      double naive_hit = 0.0;
      double union_hit = 0.0;
      double naive_precision = 0.0;
      double union_precision = 0.0;
      double naive_recall = 0.0;
      double union_recall = 0.0;
      double naive_wasted = 0.0;
      double union_wasted = 0.0;
      std::uint64_t elapsed_ns = 0;
      std::size_t measured_layers = 0;

      for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        std::array<std::array<RoutingChoice, 3>, 8> choices{};
        std::array<TokenRouting, 8> tokens{};
        for (std::size_t token = 0; token < token_count; ++token) {
          const std::uint32_t base = static_cast<std::uint32_t>(
              (iteration * 3U + token * 5U) % expert_count);
          choices[token][0] = {base, 0.62F};
          choices[token][1] = {static_cast<std::uint32_t>((base + 1U) % expert_count), 0.28F};
          choices[token][2] = {static_cast<std::uint32_t>((base + 2U) % expert_count), 0.10F};
          tokens[token] = TokenRouting{std::span<const RoutingChoice>(choices[token])};
        }

        std::array<std::uint32_t, 8> actual{};
        std::size_t actual_count = 0;
        std::array<std::uint32_t, 8> naive_raw{};
        std::array<std::uint32_t, 8> naive_budgeted{};
        std::size_t naive_count = 0;
        for (std::size_t token = 0; token < token_count; ++token) {
          const std::uint32_t base = choices[token][0].expert_id;
          const auto row = model.row(base, PredictionHorizon::one_step);
          if (!row.empty()) {
            actual[actual_count++] = row[(iteration + token) % std::min<std::size_t>(2, row.size())].expert_id;
          }
          if (!row.empty()) {
            naive_raw[naive_count++] = row[0].expert_id;
          }
        }
        const std::size_t naive_count_budgeted = deduplicate_and_budget(
            std::span<const std::uint32_t>(naive_raw).first(naive_count), resident, specs,
            budget, naive_budgeted);

        const auto start = std::chrono::steady_clock::now();
        const auto result = scheduler.schedule(
            model, std::span<const TokenRouting>(tokens).first(token_count), resident,
            specs, budget, PredictionHorizon::one_step);
        const auto stop = std::chrono::steady_clock::now();
        elapsed_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
        ++measured_layers;

        std::array<std::uint32_t, expert_count> union_ids{};
        std::size_t union_count = 0;
        for (const auto& candidate : result.selected) {
          union_ids[union_count++] = candidate.expert_id;
        }
        const EvaluationMetrics naive_metrics = evaluate_prefetch(
            std::span<const std::uint32_t>(naive_budgeted).first(naive_count_budgeted),
            std::span<const std::uint32_t>(actual).first(actual_count), specs);
        const EvaluationMetrics union_metrics = evaluate_prefetch(
            std::span<const std::uint32_t>(union_ids).first(union_count),
            std::span<const std::uint32_t>(actual).first(actual_count), specs);
        naive_hit += naive_metrics.hit_rate;
        union_hit += union_metrics.hit_rate;
        naive_precision += naive_metrics.precision;
        union_precision += union_metrics.precision;
        naive_recall += naive_metrics.recall;
        union_recall += union_metrics.recall;
        naive_wasted += naive_metrics.wasted_bytes_ratio;
        union_wasted += union_metrics.wasted_bytes_ratio;
      }

      const double divisor = static_cast<double>(measured_layers);
      const double naive_hit_avg = naive_hit / divisor;
      const double union_hit_avg = union_hit / divisor;
      const double latency_us = static_cast<double>(elapsed_ns) / divisor / 1000.0;
      const double naive_precision_avg = naive_precision / divisor;
      const double union_precision_avg = union_precision / divisor;
      const double naive_recall_avg = naive_recall / divisor;
      const double union_recall_avg = union_recall / divisor;
      const double naive_wasted_avg = naive_wasted / divisor;
      const double union_wasted_avg = union_wasted / divisor;
      const double gain = union_hit_avg - naive_hit_avg;
      csv << token_count << ',' << budget << ',' << naive_hit_avg << ',' << union_hit_avg << ','
          << gain << ',' << naive_precision_avg << ',' << union_precision_avg << ','
          << naive_recall_avg << ',' << union_recall_avg << ',' << naive_wasted_avg << ','
          << union_wasted_avg << ',' << latency_us << '\n';
      std::cout << "M=" << token_count << " budget=" << budget
                << " latency_us/layer=" << latency_us << " hit_gain=" << gain
                << " union_wasted_ratio=" << union_wasted_avg << '\n';
    }
  }
  return 0;
}
