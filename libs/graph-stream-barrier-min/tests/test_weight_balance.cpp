#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

#include <cstdint>

int main() {
  using graph_stream_barrier_min::BarrierMinimizer;
  using graph_stream_barrier_min::Dag;
  using graph_stream_barrier_min::Plan;
  using graph_stream_barrier_min::PlanOptions;
  using graph_stream_barrier_min::PlanStatus;
  using graph_stream_barrier_min::Workspace;

  Dag graph;
  graph.add_operation("heavy", 9);
  graph.add_operation("medium", 5);
  graph.add_operation("light-a", 2);
  graph.add_operation("light-b", 2);
  graph.add_operation("light-c", 2);
  Workspace workspace;
  workspace.reserve(graph.operation_count(), 2);
  Plan plan;
  plan.reserve(graph.operation_count(), graph.dependency_count());
  PlanOptions options;
  options.stream_count = 2;
  options.refinement_rounds = 3;
  test_support::expect_equal(BarrierMinimizer{}.plan(graph, options, workspace, plan),
                             PlanStatus::ok, "weighted plan succeeds");
  std::uint64_t loads[2] = {0, 0};
  for (std::size_t index = 0; index < graph.operation_count(); ++index) {
    loads[plan.stream_of()[index]] += graph.operation(static_cast<std::uint32_t>(index)).weight;
  }
  const std::uint64_t difference = loads[0] > loads[1] ? loads[0] - loads[1]
                                                       : loads[1] - loads[0];
  test_support::expect(difference <= 9, "weighted assignment remains balanced");
  return 0;
}
