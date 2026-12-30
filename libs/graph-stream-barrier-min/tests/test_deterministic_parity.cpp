#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

#include <algorithm>

namespace test_helpers {

graph_stream_barrier_min::Dag make_graph() {
  graph_stream_barrier_min::Dag graph;
  for (int index = 0; index < 12; ++index) {
    graph.add_operation("node");
  }
  for (graph_stream_barrier_min::OperationId from = 0; from < 12; ++from) {
    for (graph_stream_barrier_min::OperationId to = from + 1; to < 12; ++to) {
      if (((from * 17U + to * 7U) % 5U) == 0U) {
        graph.add_dependency(from, to);
      }
    }
  }
  return graph;
}

}  // namespace test_helpers

int main() {
  using graph_stream_barrier_min::BarrierMinimizer;
  using graph_stream_barrier_min::Plan;
  using graph_stream_barrier_min::PlanOptions;
  using graph_stream_barrier_min::Workspace;

  const auto graph = test_helpers::make_graph();
  Workspace first_workspace;
  Workspace second_workspace;
  first_workspace.reserve(graph.operation_count(), 3);
  second_workspace.reserve(graph.operation_count(), 3);
  Plan first;
  Plan second;
  first.reserve(graph.operation_count(), graph.dependency_count());
  second.reserve(graph.operation_count(), graph.dependency_count());
  PlanOptions options;
  options.stream_count = 3;
  options.refinement_rounds = 5;
  const auto first_status =
      BarrierMinimizer{}.plan(graph, options, first_workspace, first);
  const auto second_status =
      BarrierMinimizer{}.plan(graph, options, second_workspace, second);
  test_support::expect(first_status == graph_stream_barrier_min::PlanStatus::ok &&
                           second_status == graph_stream_barrier_min::PlanStatus::ok,
                       "both deterministic plans succeed");
  test_support::expect(std::equal(first.stream_of().begin(), first.stream_of().end(),
                                  second.stream_of().begin()),
                       "stream assignments are deterministic");
  test_support::expect(std::equal(first.reduced_dependencies().begin(),
                                  first.reduced_dependencies().end(),
                                  second.reduced_dependencies().begin(),
                                  second.reduced_dependencies().end()),
                       "reductions are deterministic");
  test_support::expect_equal(first.events().size(), second.events().size(),
                             "event counts are deterministic");
  return 0;
}
