#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

#include <queue>
#include <span>
#include <vector>

namespace test_helpers {

bool reachable(std::size_t count,
               std::span<const graph_stream_barrier_min::Dependency> edges,
               graph_stream_barrier_min::OperationId from,
               graph_stream_barrier_min::OperationId to) {
  std::vector<std::vector<graph_stream_barrier_min::OperationId>> outgoing(count);
  for (const auto& edge : edges) {
    outgoing[edge.from].push_back(edge.to);
  }
  std::vector<bool> visited(count, false);
  std::queue<graph_stream_barrier_min::OperationId> pending;
  pending.push(from);
  visited[from] = true;
  while (!pending.empty()) {
    const auto current = pending.front();
    pending.pop();
    for (const auto child : outgoing[current]) {
      if (child == to) {
        return true;
      }
      if (!visited[child]) {
        visited[child] = true;
        pending.push(child);
      }
    }
  }
  return false;
}

}  // namespace test_helpers

int main() {
  using graph_stream_barrier_min::BarrierMinimizer;
  using graph_stream_barrier_min::Dag;
  using graph_stream_barrier_min::Plan;
  using graph_stream_barrier_min::PlanOptions;
  using graph_stream_barrier_min::Workspace;

  Dag graph;
  for (int index = 0; index < 7; ++index) {
    graph.add_operation("node");
  }
  for (graph_stream_barrier_min::OperationId from = 0; from < 7; ++from) {
    for (graph_stream_barrier_min::OperationId to = from + 1; to < 7; ++to) {
      if ((from + to) % 2U == 0U) {
        graph.add_dependency(from, to);
      }
    }
  }
  Workspace workspace;
  workspace.reserve(graph.operation_count(), 2);
  Plan plan;
  plan.reserve(graph.operation_count(), graph.dependency_count());
  PlanOptions options;
  options.stream_count = 2;
  test_support::expect(BarrierMinimizer{}.plan(graph, options, workspace, plan) ==
                           graph_stream_barrier_min::PlanStatus::ok,
                       "reachability plan succeeds");
  for (graph_stream_barrier_min::OperationId from = 0; from < 7; ++from) {
    for (graph_stream_barrier_min::OperationId to = from + 1; to < 7; ++to) {
      test_support::expect(
          test_helpers::reachable(graph.operation_count(), graph.dependencies(), from, to) ==
              test_helpers::reachable(graph.operation_count(), plan.reduced_dependencies(), from, to),
          "reduction preserves reachability");
    }
  }
  return 0;
}
