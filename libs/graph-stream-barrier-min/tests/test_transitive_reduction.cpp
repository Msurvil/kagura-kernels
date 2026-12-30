#include "graph_stream_barrier_min/barrier_minimizer.hpp"
#include "test_support.hpp"

int main() {
  using graph_stream_barrier_min::BarrierMinimizer;
  using graph_stream_barrier_min::Dag;
  using graph_stream_barrier_min::GraphStatus;
  using graph_stream_barrier_min::Plan;
  using graph_stream_barrier_min::PlanOptions;
  using graph_stream_barrier_min::PlanStatus;
  using graph_stream_barrier_min::Workspace;

  Dag graph;
  const auto root = graph.add_operation("root");
  const auto left = graph.add_operation("left");
  const auto right = graph.add_operation("right");
  const auto join = graph.add_operation("join");
  test_support::expect_equal(graph.add_dependency(root, left), GraphStatus::ok,
                             "root-left edge");
  test_support::expect_equal(graph.add_dependency(root, right), GraphStatus::ok,
                             "root-right edge");
  test_support::expect_equal(graph.add_dependency(left, join), GraphStatus::ok,
                             "left-join edge");
  test_support::expect_equal(graph.add_dependency(right, join), GraphStatus::ok,
                             "right-join edge");
  test_support::expect_equal(graph.add_dependency(root, join), GraphStatus::ok,
                             "transitive edge");

  Workspace workspace;
  workspace.reserve(graph.operation_count(), 2);
  Plan plan;
  plan.reserve(graph.operation_count(), graph.dependency_count());
  PlanOptions options;
  options.stream_count = 2;
  const auto status = BarrierMinimizer{}.plan(graph, options, workspace, plan);
  test_support::expect_equal(status, PlanStatus::ok, "planning succeeds");
  test_support::expect_equal(plan.reduced_dependencies().size(), std::size_t{4},
                             "one transitive edge removed");
  test_support::expect_equal(plan.removed_dependency_count(), std::size_t{1},
                             "removed edge count");
  test_support::expect_equal(plan.topological_order().size(), std::size_t{4},
                             "topological order size");
  test_support::expect(plan.event_reduction_ratio() >= 0.0 &&
                           plan.event_reduction_ratio() <= 1.0,
                       "event ratio bounded");
  return 0;
}
