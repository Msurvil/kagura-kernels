#include "graph_stream_barrier_min/barrier_minimizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

namespace {

graph_stream_barrier_min::Dag make_parallel_dag(std::uint32_t node_count,
                                                std::uint32_t fan_in,
                                                std::uint32_t seed) {
  graph_stream_barrier_min::Dag graph;
  for (std::uint32_t id = 0; id < node_count; ++id) {
    graph.add_operation("op");
  }
  std::mt19937 generator(seed);
  for (std::uint32_t to = 1; to < node_count; ++to) {
    const std::uint32_t available = to < fan_in ? to : fan_in;
    std::uniform_int_distribution<std::uint32_t> pick(0, to - 1);
    for (std::uint32_t edge = 0; edge < available; ++edge) {
      graph.add_dependency(pick(generator), to);
    }
  }
  return graph;
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;
  constexpr std::uint32_t node_count = 2048;
  constexpr std::uint32_t fan_in = 7;
  constexpr std::uint32_t seed = 0x4A17B29U;
  constexpr int iterations = 20;

  const auto graph = make_parallel_dag(node_count, fan_in, seed);
  graph_stream_barrier_min::Workspace workspace;
  workspace.reserve(graph.operation_count(), 4);
  graph_stream_barrier_min::Plan plan;
  plan.reserve(graph.operation_count(), graph.dependency_count());
  graph_stream_barrier_min::PlanOptions options;
  options.stream_count = 4;
  options.refinement_rounds = 3;
  const auto warmup = graph_stream_barrier_min::BarrierMinimizer{}.plan(
      graph, options, workspace, plan);
  if (warmup != graph_stream_barrier_min::PlanStatus::ok) {
    std::cerr << "benchmark setup failed\n";
    return 1;
  }

  std::uint64_t total_microseconds = 0;
  std::uint64_t minimum_microseconds = std::numeric_limits<std::uint64_t>::max();
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const auto start = clock::now();
    const auto status = graph_stream_barrier_min::BarrierMinimizer{}.plan(
        graph, options, workspace, plan);
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - start)
            .count();
    if (status != graph_stream_barrier_min::PlanStatus::ok) {
      std::cerr << "benchmark iteration failed\n";
      return 1;
    }
    const auto measured = static_cast<std::uint64_t>(elapsed);
    total_microseconds += measured;
    minimum_microseconds = std::min(minimum_microseconds, measured);
  }

  const double average_microseconds =
      static_cast<double>(total_microseconds) / static_cast<double>(iterations);
  const double throughput = 1'000'000.0 / average_microseconds;
  std::cout << "graph-stream-barrier-min benchmark\n"
            << "nodes=" << graph.operation_count()
            << " dependencies=" << graph.dependency_count()
            << " streams=" << options.stream_count << " seed=" << seed << '\n'
            << "reduced_dependencies=" << plan.reduced_dependencies().size() << '\n'
            << "original_cross_stream_events="
            << plan.original_cross_stream_event_count() << '\n'
            << "remaining_cross_stream_events=" << plan.cross_stream_event_count()
            << '\n'
            << std::fixed << std::setprecision(4)
            << "event_reduction_ratio=" << plan.event_reduction_ratio() << '\n'
            << "latency_average_us=" << average_microseconds << '\n'
            << "latency_minimum_us=" << minimum_microseconds << '\n'
            << "throughput_plans_per_second=" << throughput << '\n';
  return 0;
}
