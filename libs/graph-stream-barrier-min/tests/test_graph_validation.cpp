#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

int main() {
  using graph_stream_barrier_min::Dag;
  using graph_stream_barrier_min::GraphStatus;

  Dag graph;
  const auto first = graph.add_operation("first");
  const auto second = graph.add_operation("second");
  const auto third = graph.add_operation("third");
  test_support::expect_equal(graph.add_dependency(first, second), GraphStatus::ok,
                             "first dependency accepted");
  test_support::expect_equal(graph.add_dependency(first, second),
                             GraphStatus::duplicate_dependency,
                             "duplicate dependency rejected");
  test_support::expect_equal(graph.add_dependency(first, first),
                             GraphStatus::self_dependency,
                             "self dependency rejected");
  test_support::expect_equal(graph.add_dependency(third, 99),
                             GraphStatus::invalid_operation,
                             "invalid operation rejected");
  test_support::expect_equal(graph.validate(), GraphStatus::ok,
                             "acyclic graph validates");

  Dag cyclic;
  const auto a = cyclic.add_operation("a");
  const auto b = cyclic.add_operation("b");
  test_support::expect_equal(cyclic.add_dependency(a, b), GraphStatus::ok,
                             "cycle edge one accepted");
  test_support::expect_equal(cyclic.add_dependency(b, a), GraphStatus::ok,
                             "cycle edge two accepted");
  test_support::expect_equal(cyclic.validate(), GraphStatus::cycle,
                             "cycle detected");
  graph_stream_barrier_min::Workspace workspace;
  workspace.reserve(cyclic.operation_count(), 2);
  graph_stream_barrier_min::Plan plan;
  plan.reserve(cyclic.operation_count(), cyclic.dependency_count());
  graph_stream_barrier_min::PlanOptions options;
  options.stream_count = 2;
  test_support::expect_equal(
      graph_stream_barrier_min::BarrierMinimizer{}.plan(cyclic, options, workspace,
                                                        plan),
      graph_stream_barrier_min::PlanStatus::invalid_graph,
      "planner rejects cyclic graph");
  return 0;
}
